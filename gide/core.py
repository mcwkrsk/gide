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
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .interfaces import Idea, IdeaGenerator, Simulator
from .utils import idea_signature, is_better, sort_ideas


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
        verbose: Print a progress log when True.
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
        max_evaluations: Optional[int] = None,
        max_restarts: int = 3,
        sideways_patience: int = 1,
        num_seeds_to_deepen: Optional[int] = None,
        target_fitness: Optional[float] = None,
        rng: Optional[random.Random] = None,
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

        # One entry per simulator.evaluate call, in call order.
        self.evaluation_history: List[float] = []
        self._best_so_far: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def evaluations_used(self) -> int:
        """Number of ``simulator.evaluate`` calls made so far."""
        return len(self.evaluation_history)

    @property
    def best_fitness(self) -> Optional[float]:
        """Best fitness observed so far, or ``None`` before any evaluation."""
        return self._best_so_far

    def run(self) -> Idea:
        """Run the search and return the best idea found."""
        # Phase 1: initial sample.
        if self.verbose:
            print(f"\n[GIDE] Generating {self.num_initial_ideas} initial ideas...")
        initial_ideas = [
            self.generator.generate_initial() for _ in range(self.num_initial_ideas)
        ]
        ranked = self._evaluate_and_rank(initial_ideas)
        if not ranked:  # pragma: no cover - guarded by constructor checks
            raise RuntimeError("no ideas could be evaluated")
        if self.verbose:
            print(f"[GIDE] Initial fitness values: {[round(k, 2) for _, k in ranked]}")

        global_best_idea, global_best_kpi = ranked[0]
        self._update_best(global_best_kpi)

        # Phase 2: greedy deepening of the top seeds.
        seeds = ranked if self.num_seeds_to_deepen is None else ranked[: self.num_seeds_to_deepen]
        for rank, (idea, kpi) in enumerate(seeds):
            if self._budget_exhausted() or self._target_reached():
                break
            if self.verbose:
                print(f"\n[GIDE] Deepening idea #{rank + 1} (fitness={kpi:.2f})...")
            cand_idea, cand_kpi = self._deepen(idea, kpi)
            if is_better(cand_kpi, global_best_kpi, self.maximize_kpi):
                global_best_idea, global_best_kpi = cand_idea, cand_kpi
                if self.verbose:
                    print(f"[GIDE] New global best: fitness={global_best_kpi:.2f}")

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
            if self.verbose:
                print(
                    f"\n[GIDE] ILS restart {restart + 1}/{self.max_restarts}: "
                    f"perturbed fitness={pert_kpi:.2f}, deepening..."
                )
            cand_idea, cand_kpi = self._deepen(pert_idea, pert_kpi)
            if is_better(cand_kpi, global_best_kpi, self.maximize_kpi):
                global_best_idea, global_best_kpi = cand_idea, cand_kpi
                if self.verbose:
                    print(f"[GIDE] ILS restart improved the global best to {global_best_kpi:.2f}")

        if self.verbose:
            print(
                f"\n[GIDE] Done. Best fitness: {global_best_kpi:.2f} "
                f"(evaluations used: {self.evaluations_used})"
            )
        return global_best_idea

    def get_convergence_curve(self) -> List[float]:
        """Best fitness after each evaluation call, in call order."""
        curve: List[float] = []
        current_best: Optional[float] = None
        for kpi in self.evaluation_history:
            if current_best is None or is_better(kpi, current_best, self.maximize_kpi):
                current_best = kpi
            curve.append(current_best)
        return curve

    # ------------------------------------------------------------------
    # Deepening walk
    # ------------------------------------------------------------------

    def _deepen(self, seed: Idea, seed_kpi: float) -> Tuple[Idea, float]:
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
                if self.verbose:
                    print(
                        f"  [Depth {depth + 1}] Improvement: "
                        f"{current_kpi:.2f} -> {best_child_kpi:.2f}"
                    )
                current, current_kpi = best_child, best_child_kpi
                visited.add(idea_signature(current))
            elif (
                sideways_used < self.sideways_patience
                and abs(best_child_kpi - current_kpi) <= 1e-12
                and idea_signature(best_child) not in visited
            ):
                sideways_used += 1
                if self.verbose:
                    print(f"  [Depth {depth + 1}] Sideways move at fitness {current_kpi:.2f}")
                current, current_kpi = best_child, best_child_kpi
                visited.add(idea_signature(current))
            else:
                if self.verbose:
                    print(f"  [Depth {depth + 1}] No improvement. Stopping this walk.")
                break
        return current, current_kpi

    def _generate_children(self, parent: Idea) -> List[Idea]:
        """Generate ``num_children_per_step`` children of ``parent``."""
        children: List[Idea] = []
        for _ in range(self.num_children_per_step):
            if self._rng.random() < self.mutation_probability:
                children.append(self.generator.generate_random_mutation(parent))
            else:
                children.append(self.generator.generate_improvement(parent))
        return children

    # ------------------------------------------------------------------
    # Evaluation bookkeeping
    # ------------------------------------------------------------------

    def _evaluate_and_rank(self, ideas: List[Idea]) -> List[Tuple[Idea, float]]:
        """Score ideas (respecting the budget) and rank best-first."""
        scored: List[Tuple[Idea, float]] = []
        for idea in ideas:
            if self._budget_exhausted():
                break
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
