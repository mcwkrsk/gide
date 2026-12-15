"""GIDE: Greedy Idea Deepening Evolution.

A reusable, problem-independent optimiser.  Concrete problems implement
``Idea``, ``IdeaGenerator``, and ``Simulator`` from ``gide.interfaces``
and hand them to :class:`GIDE`.
"""

from .caching import CachingSimulator
from .core import GIDE
from .interfaces import EvaluationResult, Idea, IdeaGenerator, Simulator

__all__ = [
    "GIDE",
    "CachingSimulator",
    "EvaluationResult",
    "Idea",
    "IdeaGenerator",
    "Simulator",
]
