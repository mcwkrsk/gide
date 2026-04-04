"""
GIDE: Greedy Idea Deepening Evolution
Универсальный эволюционный алгоритм оптимизации.
"""
from .core import GIDE
from .interfaces import Idea, IdeaGenerator, Simulator
from .caching import CachingSimulator

__all__ = ["GIDE", "Idea", "IdeaGenerator", "Simulator", "CachingSimulator"]
