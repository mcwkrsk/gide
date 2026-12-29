"""Core GIDE algorithm: crossover-assisted greedy idea deepening evolution.

The search proceeds in three phases:

1. Sample ``num_initial_ideas`` random ideas and rank them by fitness.
2. Greedily deepen the best seeds: repeatedly generate children of the
   current idea (local improvements, mutations, and **recombinations with
   elite ideas**) and move to the best child while it improves the parent.
   Equal-fitness "sideways" moves are allowed a limited number of times
   (``sideways_patience``) so the search can cross plateaus instead of
   stopping at the first flat step.
3. Iterated local search (ILS): perturb the global best idea with strong
   mutations or elite recombinations and deepen each perturbation, keeping
   the overall winner.  This is the mechanism that escapes local optima.

Why crossover assistance: a strictly single-line descent cannot combine
complementary strengths of two different good solutions (for example, one
tactic's low interceptor exposure with another's terminal accuracy).
Maintaining a diverse elite archive (best fitness slots plus genotypically
distinct slots) and allocating a fraction of each child batch to
``generator.crossover(parent, mate)`` gives GIDE recombination power while
retaining greedy deepening as the primary search operator.  Local children
use ``generator.structured_improvements`` -- a rotating, deterministic
coordinate sweep over every parameter and both step directions -- instead
of repeated random single-parameter guesses.  Setting
``crossover_probability=0``, ``ils_crossover_probability=0`` and
``structured_step_probability=0`` restores the original mutation-only GIDE
behaviour.  An optional memetic population phase
(``population_size > 0``) can further interleave population generations
with deepening.

Every phase honours ``max_evaluations`` (counted in calls to
``simulator.evaluate``; with a :class:`CachingSimulator` the number of
*real* simulations is the cache-miss count) and stops early once
``target_fitness`` is reached.

Optional capabilities:

* ``n_workers > 1`` evaluates each batch of children in a process pool.
  Workers receive a copy of the simulator; deterministic per-idea
  simulators (such as ``DroneSimulator``) give identical results
  regardless of which worker evaluates an idea.
* ``checkpoint_path`` atomically writes JSON checkpoints (best idea,
  fitness, elite archive, evaluation history) after every phase; a later
  run with ``resume=True`` restores them and continues with ILS restarts
  under its own (possibly larger) budget.

Progress is reported through the ``gide.core`` logger (structured logging;
configure handlers/levels in the host application).  ``verbose`` maps to
the logger level for convenience.
"""

from __future__ import annotations

import json
import logging
import os
import random
from concurrent.futures import ProcessPoolExecutor

from .interfaces import Idea, IdeaGenerator, Simulator
from .utils import idea_signature, is_better, sort_ideas

log = logging.getLogger(__name__)

# Worker-process simulator (set by _init_worker in each pool process).
_WORKER_SIMULATOR: Simulator | None = None


def _init_worker(simulator: Simulator) -> None:
    global _WORKER_SIMULATOR
    _WORKER_SIMULATOR = simulator


def _worker_evaluate(idea: Idea) -> float:
    if _WORKER_SIMULATOR is None:  # pragma: no cover - pool misconfiguration
        raise RuntimeError("worker simulator was not initialised")
    return float(_WORKER_SIMULATOR.evaluate(idea))


class GIDE:
    """Crossover-assisted Greedy Idea Deepening Evolution optimiser.

    Args:
        generator: Creates initial ideas, improvements, mutations, and
            (optionally) crossovers.
        simulator: Scores ideas.
        num_initial_ideas: Size of the initial random sample.
        max_deepening_depth: Maximum number of greedy steps per walk.
        mutation_probability: Probability that a non-crossover child is a
            mutation rather than a local improvement.
        num_children_per_step: Children evaluated at each deepening step.
        maximize_kpi: Minimise fitness when False, maximise when True.
        verbose: Log progress at INFO level when True, WARNING otherwise.
        max_evaluations: Hard budget of ``simulator.evaluate`` calls;
            ``None`` means unbounded.
        max_restarts: Number of ILS perturbations of the global best
            after the initial deepening phase.
        sideways_patience: How many equal-fitness moves a walk may take
            before giving up.
        num_seeds_to_deepen: Deepen at most this many top-ranked initial
            ideas; ``None`` deepens all of them.
        target_fitness: Stop as soon as the best fitness reaches this
            value (``<=`` when minimising, ``>=`` when maximising).
        rng: Randomness source for child generation; inject a seeded
            ``random.Random`` for reproducible runs.
        n_workers: Size of the child-evaluation process pool; 1 disables
            parallelism.  Only used inside :meth:`run`.
        checkpoint_path: If set, atomically write JSON checkpoints here.
        resume: If True and a checkpoint file exists, restore the best
            idea/history and continue with ILS restarts.
        crossover_probability: Probability that a deepening child is
            produced by recombining the parent with an elite archive
            member instead of mutation/improvement.
        elite_pool_size: Maximum number of distinct best ideas kept in
            the recombination archive.
        ils_crossover_probability: Probability that an ILS restart is
            seeded by an elite crossover instead of a random mutation.
        crossover_polish_probability: Probability that a crossover child
            additionally receives local improvement steps before
            evaluation.
        crossover_polish_steps: Number of chained local improvement steps
            applied when polishing a crossover child.
        elite_diversity_size: Number of archive slots reserved for
            genotypically diverse (but reasonably fit) ideas so crossover
            does not collapse onto a single basin.
        restart_from_elite_probability: Probability that an ILS restart
            starts from a fitness-biased elite instead of the global best.
        elite_refresh_interval: Number of new distinct ideas between
            diversity-aware archive rebuilds.
        structured_step_probability: Probability that local deepening
            children come from the generator's systematic coordinate
            neighbourhood instead of random single-parameter steps.
        population_size: Number of top elites used in memetic population
            generations (0 disables the memetic phase).  Every second ILS
            iteration generates crossover + local-search children for
            these elites and deepens the best offspring, combining GA-style
            population recombination with GIDE-style greedy deepening.
        multi_parent_depth: Number of distinct elites merged into each
            recombination child (1 = standard two-parent crossover).
            Iteratively crossing with several diverse elites preserves
            good alleles from more than two basins at once.
    """

    def __init__(
        self,
        generator: IdeaGenerator,
        simulator: Simulator,
        num_initial_ideas: int = 8,
        max_deepening_depth: int = 5,
        mutation_probability: float = 0.2,
        num_children_per_step: int = 5,
        maximize_kpi: bool = False,
        verbose: bool = True,
        max_evaluations: int | None = None,
        max_restarts: int = 3,
        sideways_patience: int = 1,
        num_seeds_to_deepen: int | None = None,
        target_fitness: float | None = None,
        rng: random.Random | None = None,
        n_workers: int = 1,
        checkpoint_path: str | None = None,
        resume: bool = False,
        crossover_probability: float = 0.4,
        elite_pool_size: int = 6,
        ils_crossover_probability: float = 0.5,
        crossover_polish_probability: float = 0.5,
        crossover_polish_steps: int = 1,
        elite_diversity_size: int = 4,
        restart_from_elite_probability: float = 0.7,
        elite_refresh_interval: int = 10,
        structured_step_probability: float = 1.0,
        population_size: int = 0,
        multi_parent_depth: int = 1,
    ) -> None:
        if num_initial_ideas < 1:
            raise ValueError("num_initial_ideas must be at least 1")
        if max_deepening_depth < 0:
            raise ValueError("max_deepening_depth must be non-negative")
        if num_children_per_step < 1:
            raise ValueError("num_children_per_step must be at least 1")
        if not 0.0 <= mutation_probability <= 1.0:
            raise ValueError("mutation_probability must lie in [0, 1]")
        if max_evaluations is not None and max_evaluations < 1:
            raise ValueError("max_evaluations must be at least 1 or None")
        if max_restarts < 0:
            raise ValueError("max_restarts must be non-negative")
        if sideways_patience < 0:
            raise ValueError("sideways_patience must be non-negative")
        if num_seeds_to_deepen is not None and num_seeds_to_deepen < 1:
            raise ValueError("num_seeds_to_deepen must be at least 1 or None")
        if n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        for name, value in (
            ("crossover_probability", crossover_probability),
            ("ils_crossover_probability", ils_crossover_probability),
            ("crossover_polish_probability", crossover_polish_probability),
            ("restart_from_elite_probability", restart_from_elite_probability),
            ("structured_step_probability", structured_step_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if elite_pool_size < 2:
            raise ValueError("elite_pool_size must be at least 2")
        if elite_diversity_size < 0:
            raise ValueError("elite_diversity_size must be non-negative")
        if elite_pool_size + elite_diversity_size < 2:
            raise ValueError("the elite archive must hold at least 2 ideas")
        if crossover_polish_steps < 0:
            raise ValueError("crossover_polish_steps must be non-negative")
        if elite_refresh_interval < 1:
            raise ValueError("elite_refresh_interval must be at least 1")
        if population_size < 0:
            raise ValueError("population_size must be non-negative")
        if multi_parent_depth < 1:
            raise ValueError("multi_parent_depth must be at least 1")

        self.generator = generator
        self.simulator = simulator
        self.num_initial_ideas = num_initial_ideas
        self.max_deepening_depth = max_deepening_depth
        self.mutation_probability = mutation_probability
        self.num_children_per_step = num_children_per_step
        self.maximize_kpi = maximize_kpi
        self.verbose = verbose
        self.max_evaluations = max_evaluations
        self.max_restarts = max_restarts
        self.sideways_patience = sideways_patience
        self.num_seeds_to_deepen = num_seeds_to_deepen
        self.target_fitness = target_fitness
        self._rng = rng if rng is not None else random.Random()
        self.n_workers = n_workers
        self.checkpoint_path = checkpoint_path
        self.resume = resume
        self.crossover_probability = crossover_probability
        self.elite_pool_size = elite_pool_size
        self.ils_crossover_probability = ils_crossover_probability
        self.crossover_polish_probability = crossover_polish_probability
        self.crossover_polish_steps = crossover_polish_steps
        self.elite_diversity_size = elite_diversity_size
        self.restart_from_elite_probability = restart_from_elite_probability
        self.elite_refresh_interval = elite_refresh_interval
        self.structured_step_probability = structured_step_probability
        self.population_size = population_size
        self.multi_parent_depth = multi_parent_depth
        self._executor: ProcessPoolExecutor | None = None

        # One entry per simulator.evaluate call, in call order.
        self.evaluation_history: list[float] = []
        self._best_so_far: float | None = None
        # Distinct best ideas (idea, fitness), sorted best-first.
        self.elite_pool: list[tuple[Idea, float]] = []
        # All distinct ideas seen so far (signature -> (idea, fitness)).
        self._seen_ideas: dict[str, tuple[Idea, float]] = {}
        self._seen_since_refresh = 0

        if verbose:
            if not logging.getLogger().handlers:
                logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
            log.setLevel(logging.INFO)
        else:
            log.setLevel(logging.WARNING)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def evaluations_used(self) -> int:
        """Number of ``simulator.evaluate`` calls made so far."""
        return len(self.evaluation_history)

    @property
    def best_fitness(self) -> float | None:
        """Best fitness observed so far, or ``None`` before any evaluation."""
        return self._best_so_far

    def run(self) -> Idea:
        """Run the search and return the best idea found."""
        resumed: tuple[Idea, float] | None = None
        if self.resume and self.checkpoint_path and os.path.exists(self.checkpoint_path):
            resumed = self._load_checkpoint()

        executor: ProcessPoolExecutor | None = None
        if self.n_workers > 1:
            try:
                executor = ProcessPoolExecutor(
                    max_workers=self.n_workers,
                    initializer=_init_worker,
                    initargs=(self.simulator,),
                )
            except Exception as exc:  # pragma: no cover - platform dependent
                log.warning("Could not start worker pool (%s); falling back to sequential evaluation", exc)
                executor = None
        self._executor = executor
        try:
            return self._run_search(resumed)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            self._executor = None

    def get_convergence_curve(self) -> list[float]:
        """Best fitness after each evaluation call, in call order."""
        curve: list[float] = []
        current_best: float | None = None
        for kpi in self.evaluation_history:
            if current_best is None or is_better(kpi, current_best, self.maximize_kpi):
                current_best = kpi
            curve.append(current_best)
        return curve

    # ------------------------------------------------------------------
    # Search phases
    # ------------------------------------------------------------------

    def _run_search(self, resumed: tuple[Idea, float] | None) -> Idea:
        if resumed is not None:
            global_best_idea, global_best_kpi = resumed
            log.info(
                "[GIDE] Resumed from checkpoint: best fitness %.2f, %d evaluations restored",
                global_best_kpi, self.evaluations_used,
            )
        else:
            # Phase 1: initial sample.
            log.info("[GIDE] Generating %d initial ideas...", self.num_initial_ideas)
            initial_ideas = [
                self.generator.generate_initial() for _ in range(self.num_initial_ideas)
            ]
            ranked = self._evaluate_and_rank(initial_ideas)
            if not ranked:  # pragma: no cover - guarded by constructor checks
                raise RuntimeError("no ideas could be evaluated")
            log.info("[GIDE] Initial fitness values: %s", [round(k, 2) for _, k in ranked])
            global_best_idea, global_best_kpi = ranked[0]
            self._update_best(global_best_kpi)
            self._write_checkpoint("initial", global_best_idea, global_best_kpi)

            # Phase 2: greedy deepening of the top seeds.
            seeds = ranked if self.num_seeds_to_deepen is None else ranked[: self.num_seeds_to_deepen]
            for rank, (idea, kpi) in enumerate(seeds):
                if self._budget_exhausted() or self._target_reached():
                    break
                log.info("[GIDE] Deepening idea #%d (fitness=%.2f)...", rank + 1, kpi)
                cand_idea, cand_kpi = self._deepen(idea, kpi)
                if is_better(cand_kpi, global_best_kpi, self.maximize_kpi):
                    global_best_idea, global_best_kpi = cand_idea, cand_kpi
                    log.info("[GIDE] New global best: fitness=%.2f", global_best_kpi)
                self._write_checkpoint("deepening", global_best_idea, global_best_kpi)

        # Phase 3: memetic population generations + iterated local search.
        for restart in range(self.max_restarts):
            if self._budget_exhausted() or self._target_reached():
                break
            if self.population_size > 0 and restart % 2 == 0:
                scored = self._population_generation()
                if not scored:
                    break
                pert_idea, pert_kpi = scored[0]
                log.info(
                    "[GIDE] Memetic generation %d: best offspring fitness=%.2f, deepening...",
                    restart // 2 + 1, pert_kpi,
                )
            else:
                perturbed = self._perturb_for_restart(global_best_idea)
                scored = self._evaluate_and_rank([perturbed])
                if not scored:
                    break
                pert_idea, pert_kpi = scored[0]
                log.info(
                    "[GIDE] ILS restart %d/%d: perturbed fitness=%.2f, deepening...",
                    restart + 1, self.max_restarts, pert_kpi,
                )
            self._update_best(pert_kpi)
            cand_idea, cand_kpi = self._deepen(pert_idea, pert_kpi)
            if is_better(cand_kpi, global_best_kpi, self.maximize_kpi):
                global_best_idea, global_best_kpi = cand_idea, cand_kpi
                log.info("[GIDE] ILS restart improved the global best to %.2f", global_best_kpi)
            self._write_checkpoint("ils", global_best_idea, global_best_kpi)

        log.info(
            "[GIDE] Done. Best fitness: %.2f (evaluations used: %d)",
            global_best_kpi, self.evaluations_used,
        )
        return global_best_idea

    # ------------------------------------------------------------------
    # Deepening walk and recombination
    # ------------------------------------------------------------------

    def _deepen(self, seed: Idea, seed_kpi: float) -> tuple[Idea, float]:
        """Walk greedily from ``seed``, moving to the best improving child.

        Equal-fitness children are accepted up to ``sideways_patience``
        times (without revisiting signatures) to cross plateaus.  The walk
        stops at the first step with no improvement, at the depth limit,
        or when the evaluation budget is exhausted.
        """
        current, current_kpi = seed, seed_kpi
        visited = {idea_signature(current)}
        sideways_used = 0

        for depth in range(self.max_deepening_depth):
            if self._budget_exhausted():
                break
            children = self._generate_children(current)
            ranked_children = self._evaluate_and_rank(children)
            if not ranked_children:
                break
            best_child, best_child_kpi = ranked_children[0]
            self._update_best(best_child_kpi)

            if is_better(best_child_kpi, current_kpi, self.maximize_kpi):
                log.info(
                    "  [Depth %d] Improvement: %.2f -> %.2f",
                    depth + 1, current_kpi, best_child_kpi,
                )
                current, current_kpi = best_child, best_child_kpi
                visited.add(idea_signature(current))
            elif (
                sideways_used < self.sideways_patience
                and abs(best_child_kpi - current_kpi) <= 1e-12
                and idea_signature(best_child) not in visited
            ):
                sideways_used += 1
                log.info("  [Depth %d] Sideways move at fitness %.2f", depth + 1, current_kpi)
                current, current_kpi = best_child, best_child_kpi
                visited.add(idea_signature(current))
            else:
                log.info("  [Depth %d] No improvement. Stopping this walk.", depth + 1)
                break
        return current, current_kpi

    def _crossover_available(self) -> bool:
        """Return True when the generator supports idea recombination."""
        crossover = getattr(self.generator, "crossover", None)
        return callable(crossover) and len(self.elite_pool) >= 2

    def _select_mate(self, parent: Idea, excluded: set[str] | None = None) -> Idea | None:
        """Select a distinct, preferably genotypically different elite mate."""
        excluded_sigs = excluded if excluded is not None else {idea_signature(parent)}
        candidates = [
            (idea, kpi) for idea, kpi in self.elite_pool
            if idea_signature(idea) not in excluded_sigs
        ]
        if not candidates:
            return None
        # Bias toward distant mates so recombination explores fresh
        # parameter combinations instead of re-crossing near-clones.
        if len(candidates) >= 3:
            scored = [
                (self._parameter_distance(parent, idea) + self._rng.random() * 0.2, idea)
                for idea, _ in candidates
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            pool = [idea for _, idea in scored[: max(2, len(scored) // 2)]]
        else:
            pool = [idea for idea, _ in candidates]
        return self._rng.choice(pool)

    @staticmethod
    def _parameter_distance(a: Idea, b: Idea) -> float:
        """Normalised Hamming distance over the ideas' parameter dictionaries."""
        da, db = a.to_dict(), b.to_dict()
        keys = set(da) | set(db)
        if not keys:
            return 0.0
        return sum(1 for key in keys if da.get(key) != db.get(key)) / len(keys)

    def _crossover_child(self, parent: Idea) -> Idea | None:
        """Produce a polished multi-parent recombination of ``parent``."""
        if not self._crossover_available():
            return None
        child = parent
        used = {idea_signature(parent)}
        try:
            for _ in range(self.multi_parent_depth):
                mate = self._select_mate(child, excluded=used)
                if mate is None:
                    break
                used.add(idea_signature(mate))
                child = self.generator.crossover(child, mate)
        except NotImplementedError:  # generator without crossover support
            return None
        if self._rng.random() < self.crossover_polish_probability:
            for _ in range(self.crossover_polish_steps):
                child = self.generator.generate_improvement(child)
        return child

    def _restart_seed(self, best: Idea) -> Idea:
        """Choose an ILS restart base: global best or a fitness-biased elite."""
        if (
            self.restart_from_elite_probability > 0
            and self.elite_pool
            and self._rng.random() < self.restart_from_elite_probability
        ):
            pool_size = max(1, min(len(self.elite_pool), self.elite_pool_size))
            return self._rng.choice(self.elite_pool[:pool_size])[0]
        return best

    def _perturb_for_restart(self, best: Idea) -> Idea:
        """Seed an ILS restart by elite crossover or a random mutation."""
        base = self._restart_seed(best)
        if self._rng.random() < self.ils_crossover_probability:
            child = self._crossover_child(base)
            if child is not None:
                # Add a small perturbation so restarts do not collapse to
                # an already-evaluated elite combination.
                if self._rng.random() < 0.5:
                    child = self.generator.generate_random_mutation(child)
                return child
        return self.generator.generate_random_mutation(base)

    def _population_generation(self) -> list[tuple[Idea, float]]:
        """Evaluate crossover + local-search offspring for the top elites.

        Each elite contributes one recombination child (polished by local
        steps) and one local/mutation child.  The batch is scored and
        ranked together, then the best offspring is greedily deepened by
        the caller.  This gives GIDE population-level diversity without
        giving up greedy intensification.
        """
        elites = self.elite_pool[: min(self.population_size, len(self.elite_pool))]
        batch: list[Idea] = []
        for parent, _ in elites:
            if self._budget_exhausted():
                break
            cross = self._crossover_child(parent)
            if cross is not None:
                batch.append(cross)
            if self._rng.random() < self.mutation_probability:
                batch.append(self.generator.generate_random_mutation(parent))
            elif self._rng.random() < self.structured_step_probability:
                structured = getattr(self.generator, "structured_improvements", None)
                if callable(structured):
                    try:
                        batch.extend(structured(parent, 1))
                    except NotImplementedError:
                        batch.append(self.generator.generate_improvement(parent))
                else:
                    batch.append(self.generator.generate_improvement(parent))
            else:
                batch.append(self.generator.generate_improvement(parent))
        return self._evaluate_and_rank(batch)

    def _generate_children(self, parent: Idea) -> list[Idea]:
        """Generate ``num_children_per_step`` children with exact allocation.

        ``crossover_probability`` sets the number of elite-recombination
        children; the remaining slots are filled by systematic coordinate
        neighbours (with probability ``structured_step_probability``) or
        by the generator's random improvement/mutation operators.
        """
        n_cross = round(self.num_children_per_step * self.crossover_probability)
        children: list[Idea] = []
        for _ in range(n_cross):
            child = self._crossover_child(parent)
            if child is not None:
                children.append(child)

        n_local = self.num_children_per_step - len(children)
        if (
            n_local > 1
            and self.structured_step_probability > 0
            and self._rng.random() < self.structured_step_probability
        ):
            structured = getattr(self.generator, "structured_improvements", None)
            if callable(structured):
                try:
                    children.extend(structured(parent, n_local))
                    return children
                except NotImplementedError:
                    pass

        for _ in range(n_local):
            if self._rng.random() < self.mutation_probability:
                children.append(self.generator.generate_random_mutation(parent))
            else:
                children.append(self.generator.generate_improvement(parent))
        return children

    # ------------------------------------------------------------------
    # Evaluation bookkeeping
    # ------------------------------------------------------------------

    def _evaluate_and_rank(self, ideas: list[Idea]) -> list[tuple[Idea, float]]:
        """Score ideas (respecting the budget) and rank best-first."""
        if self.max_evaluations is not None:
            remaining = max(0, self.max_evaluations - self.evaluations_used)
            ideas = ideas[:remaining]
        if not ideas:
            return []

        scored: list[tuple[Idea, float]] = []
        if self._executor is not None and len(ideas) > 1:
            values = list(self._executor.map(_worker_evaluate, ideas))
            for idea, kpi in zip(ideas, values, strict=True):
                self.evaluation_history.append(kpi)
                scored.append((idea, kpi))
        else:
            for idea in ideas:
                kpi = float(self.simulator.evaluate(idea))
                self.evaluation_history.append(kpi)
                scored.append((idea, kpi))
        self._update_elite_pool(scored)
        return sort_ideas(scored, self.maximize_kpi)

    def _update_elite_pool(self, scored: list[tuple[Idea, float]]) -> None:
        """Maintain a diversity-aware recombination archive.

        ``elite_pool_size`` slots hold the best distinct ideas; when
        ``elite_diversity_size > 0``, additional slots hold the most
        genotypically distinct ideas among the best ``archive_candidates``
        seen so far.  The archive is rebuilt lazily every
        ``elite_refresh_interval`` new ideas to bound overhead.
        """
        for idea, kpi in scored:
            sig = idea_signature(idea)
            if sig not in self._seen_ideas:
                self._seen_ideas[sig] = (idea, kpi)
                self._seen_since_refresh += 1

        if self._seen_since_refresh < self.elite_refresh_interval and len(self.elite_pool) >= 2:
            return
        self._seen_since_refresh = 0

        ranked = sort_ideas(list(self._seen_ideas.values()), self.maximize_kpi)
        chosen = ranked[: self.elite_pool_size]
        if self.elite_diversity_size > 0:
            archive_candidates = ranked[: max(self.elite_pool_size + self.elite_diversity_size * 4, 40)]
            while len(chosen) < self.elite_pool_size + self.elite_diversity_size and archive_candidates:
                best_candidate = max(
                    archive_candidates,
                    key=lambda item: min(
                        (self._parameter_distance(item[0], existing[0]) for existing in chosen),
                        default=1.0,
                    ),
                )
                if best_candidate not in chosen:
                    chosen.append(best_candidate)
                archive_candidates.remove(best_candidate)
        self.elite_pool = chosen

    def _update_best(self, kpi: float) -> None:
        if self._best_so_far is None or is_better(kpi, self._best_so_far, self.maximize_kpi):
            self._best_so_far = kpi

    def _budget_exhausted(self) -> bool:
        return self.max_evaluations is not None and self.evaluations_used >= self.max_evaluations

    def _target_reached(self) -> bool:
        if self.target_fitness is None or self._best_so_far is None:
            return False
        if self.maximize_kpi:
            return self._best_so_far >= self.target_fitness
        return self._best_so_far <= self.target_fitness

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _write_checkpoint(self, stage: str, best_idea: Idea, best_kpi: float) -> None:
        if not self.checkpoint_path:
            return
        payload = {
            "version": 3,
            "stage": stage,
            "maximize_kpi": self.maximize_kpi,
            "best_fitness": float(best_kpi),
            "best_idea": best_idea.to_dict(),
            "elite_pool": [
                {"idea": idea.to_dict(), "fitness": float(kpi)}
                for idea, kpi in self.elite_pool
            ],
            "evaluation_history": list(self.evaluation_history),
            "evaluations_used": self.evaluations_used,
        }
        tmp_path = self.checkpoint_path + ".tmp"
        directory = os.path.dirname(os.path.abspath(self.checkpoint_path))
        os.makedirs(directory, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
        os.replace(tmp_path, self.checkpoint_path)

    def _load_checkpoint(self) -> tuple[Idea, float]:
        with open(self.checkpoint_path, encoding="utf-8") as fh:  # type: ignore[arg-type]
            payload = json.load(fh)
        if bool(payload.get("maximize_kpi")) != bool(self.maximize_kpi):
            raise ValueError("checkpoint was written with the opposite optimisation direction")
        idea_from_dict = getattr(self.generator, "idea_from_dict", None)
        if idea_from_dict is None:  # pragma: no cover - interface provides a default
            raise RuntimeError("generator does not support idea_from_dict()")
        idea = idea_from_dict(payload["best_idea"])  # may raise NotImplementedError
        self.evaluation_history = [float(v) for v in payload.get("evaluation_history", [])]
        self.elite_pool = [
            (idea_from_dict(entry["idea"]), float(entry["fitness"]))
            for entry in payload.get("elite_pool", [])
        ]
        best_kpi = float(payload["best_fitness"])
        self._best_so_far = best_kpi
        return idea, best_kpi
