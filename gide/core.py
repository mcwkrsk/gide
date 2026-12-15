"""Core GIDE algorithm: greedy idea deepening evolution.

The search proceeds in three phases:

1. Sample ``num_initial_ideas`` random ideas and rank them by fitness.
2. Greedily deepen the best seeds: repeatedly generate children of the
   current idea (local improvements, plus mutations with probability
   ``mutation_probability``) and move to the best child while it improves
   the parent.  Equal-fitness "sideways" moves are allowed a limited
   number of times (``sideways_patience``) so the search can cross
   plateaus instead of stopping at the first flat step.
3. Iterated local search (ILS): perturb the global best idea with strong
   mutations and deepen each perturbation, keeping the overall winner.
   This is the mechanism that escapes local optima -- a single strictly
   greedy walk cannot.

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
  fitness, evaluation history) after every phase; a later run with
  ``resume=True`` restores the best idea and history and continues with
  ILS restarts under its own (possibly larger) budget.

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
    """Greedy Idea Deepening Evolution optimiser.

    Args:
        generator: Creates initial ideas, improvements, and mutations.
        simulator: Scores ideas.
        num_initial_ideas: Size of the initial random sample.
        max_deepening_depth: Maximum number of greedy steps per walk.
        mutation_probability: Probability that a child is a mutation
            rather than a local improvement.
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
        self._executor: ProcessPoolExecutor | None = None

        # One entry per simulator.evaluate call, in call order.
        self.evaluation_history: list[float] = []
        self._best_so_far: float | None = None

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

        # Phase 3: iterated local search around the global best.
        for restart in range(self.max_restarts):
            if self._budget_exhausted() or self._target_reached():
                break
            perturbed = self.generator.generate_random_mutation(global_best_idea)
            scored = self._evaluate_and_rank([perturbed])
            if not scored:
                break
            pert_idea, pert_kpi = scored[0]
            self._update_best(pert_kpi)
            log.info(
                "[GIDE] ILS restart %d/%d: perturbed fitness=%.2f, deepening...",
                restart + 1, self.max_restarts, pert_kpi,
            )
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
    # Deepening walk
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

    def _generate_children(self, parent: Idea) -> list[Idea]:
        """Generate ``num_children_per_step`` children of ``parent``."""
        children: list[Idea] = []
        for _ in range(self.num_children_per_step):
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
        return sort_ideas(scored, self.maximize_kpi)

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
            "version": 1,
            "stage": stage,
            "maximize_kpi": self.maximize_kpi,
            "best_fitness": float(best_kpi),
            "best_idea": best_idea.to_dict(),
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
        best_kpi = float(payload["best_fitness"])
        self._best_so_far = best_kpi
        return idea, best_kpi
