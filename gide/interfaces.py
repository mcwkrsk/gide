"""Abstract interfaces of GIDE.

These classes define the contract that any optimisation problem must
implement in order to be solved by the GIDE algorithm.  A problem supplies
ideas (candidate solutions), a generator that creates and mutates ideas,
and a simulator that scores them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationResult:
    """Detailed result of scoring one idea.

    Attributes:
        fitness: Scalar score used for ranking.  Lower is better when the
            algorithm minimises, higher is better when it maximises.  The
            encoding of feasibility into this scalar is the simulator's
            responsibility (see ``DroneSimulator`` for an example).
        feasible: Whether the idea satisfies the problem constraints, if
            the problem defines feasibility.  ``None`` when not applicable.
        metrics: Arbitrary additional measurements (probabilities, costs,
            constraint values) kept for reporting and analysis.
    """

    fitness: float
    feasible: bool | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class Idea(ABC):
    """A candidate solution: one point in the search space."""

    @abstractmethod
    def clone(self) -> Idea:
        """Return a deep copy of this idea."""
        ...

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of this idea."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.to_dict()})"


class IdeaGenerator(ABC):
    """Creates initial ideas, local improvements, and mutations.

    The three operations give the algorithm three search scales:

    * ``generate_initial`` -- broad uniform sampling of the whole space;
    * ``generate_improvement`` -- a small local step from a parent;
    * ``generate_random_mutation`` -- a large perturbation used to escape
      local optima (iterated local search restarts).
    """

    @abstractmethod
    def generate_initial(self) -> Idea:
        """Generate a random initial idea."""
        ...

    @abstractmethod
    def generate_improvement(self, parent: Idea) -> Idea:
        """Generate a small local modification of ``parent``."""
        ...

    @abstractmethod
    def generate_random_mutation(self, parent: Idea) -> Idea:
        """Generate a strongly perturbed version of ``parent``."""
        ...

    def structured_improvements(self, parent: Idea, count: int) -> list[Idea]:
        """Generate ``count`` systematic single-parameter neighbours.

        Optional; GIDE falls back to random :meth:`generate_improvement`
        when this is unavailable.  A structured neighbourhood cycles
        through parameters and both step directions instead of relying
        on repeated random choices, which makes greedy deepening far
        more evaluation-efficient.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement structured_improvements(); "
            "random local steps will be used instead"
        )

    def crossover(self, parent_a: Idea, parent_b: Idea) -> Idea:
        """Recombine two ideas (optional; enables crossover-assisted GIDE).

        The default implementation raises ``NotImplementedError``; GIDE
        degrades gracefully to mutation-only search when it is absent.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement crossover(); "
            "crossover-assisted search is unavailable for this generator"
        )

    def idea_from_dict(self, data: dict[str, Any]) -> Idea:
        """Reconstruct an idea from :meth:`Idea.to_dict` output.

        Only required for checkpoint/resume support.  Generators that do
        not implement it raise ``NotImplementedError`` when a checkpoint
        is loaded.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement idea_from_dict(); "
            "checkpoint resume is unavailable for this generator"
        )


class Simulator(ABC):
    """Scores ideas.  ``evaluate`` returns a single ranking scalar."""

    @abstractmethod
    def evaluate(self, idea: Idea) -> float:
        """Return the fitness of ``idea`` (lower is better by default)."""
        ...

    def evaluate_detailed(self, idea: Idea) -> EvaluationResult:
        """Return the fitness together with feasibility and metrics.

        The default implementation wraps :meth:`evaluate`; simulators that
        can report richer information should override it.
        """
        return EvaluationResult(fitness=float(self.evaluate(idea)))
