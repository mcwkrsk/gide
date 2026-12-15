"""Small scoring helpers shared by the algorithm components."""

from __future__ import annotations

import hashlib
import json
from typing import TypeVar

T = TypeVar("T")


def is_better(a: float, b: float, maximize: bool) -> bool:
    """Return True when fitness ``a`` is strictly better than ``b``."""
    return a > b if maximize else a < b


def is_at_least_as_good(a: float, b: float, maximize: bool) -> bool:
    """Return True when fitness ``a`` is better than or equal to ``b``."""
    return a >= b if maximize else a <= b


def best_of(items: list[tuple[T, float]], maximize: bool) -> tuple[T, float]:
    """Return the best ``(item, fitness)`` pair from a non-empty list."""
    return max(items, key=lambda x: x[1]) if maximize else min(items, key=lambda x: x[1])


def sort_ideas(items: list[tuple[T, float]], maximize: bool) -> list[tuple[T, float]]:
    """Sort ``(item, fitness)`` pairs from best to worst."""
    return sorted(items, key=lambda x: x[1], reverse=maximize)


def idea_signature(idea) -> str:
    """Return a stable signature of an idea for cycle detection."""
    payload = json.dumps(idea.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()
