"""Caching wrapper for simulators.

The wrapper memoises ``evaluate`` results keyed by a stable signature of
the idea.  Two refinements matter in practice:

* If the wrapped simulator exposes ``effective_signature(idea)``, the
  cache key is built from that reduced representation instead of the raw
  parameters.  Ideas that are equivalent for the simulator (for example,
  two altitudes inside the same altitude band) then share one entry.
* If the wrapped simulator exposes ``config_fingerprint``, the value is
  mixed into the key, so results are never reused across configurations.

An optional ``max_size`` bounds the cache with LRU eviction.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any

from .interfaces import EvaluationResult, Idea, Simulator


class CachingSimulator(Simulator):
    """Memoising decorator for any :class:`Simulator`.

    Example:
        >>> cached = CachingSimulator(base_simulator)
        >>> cached.evaluate(idea)  # runs the simulation
        >>> cached.evaluate(idea)  # served from the cache
    """

    def __init__(self, simulator: Simulator, max_size: int | None = None) -> None:
        """Wrap ``simulator``.

        Args:
            simulator: Simulator whose results are memoised.
            max_size: Maximum number of cached entries (LRU eviction);
                ``None`` keeps the cache unbounded.
        """
        if max_size is not None and max_size < 1:
            raise ValueError("max_size must be at least 1 or None")
        self._simulator = simulator
        self._max_size = max_size
        try:
            self._config_key = str(getattr(simulator, "config_fingerprint", "") or "")
        except Exception:
            self._config_key = ""
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._detailed_cache: OrderedDict[str, EvaluationResult] = OrderedDict()
        self._hits = 0
        self._misses = 0

    # -- Simulator interface ------------------------------------------------

    def evaluate(self, idea: Idea) -> float:
        """Return the fitness of ``idea``, from cache when possible.

        Both caches are populated from a single underlying
        ``evaluate_detailed`` call, so detailed metrics remain available
        for ideas that were first scored through ``evaluate``.
        """
        return self.evaluate_detailed(idea).fitness

    def evaluate_detailed(self, idea: Idea) -> EvaluationResult:
        """Return the detailed result, sharing the cache with ``evaluate``."""
        key = self._cache_key(idea)
        if key in self._detailed_cache:
            self._hits += 1
            self._cache.move_to_end(key)
            self._detailed_cache.move_to_end(key)
            return self._detailed_cache[key]
        self._misses += 1
        result = self._simulator.evaluate_detailed(idea)
        self._cache[key] = float(result.fitness)
        self._detailed_cache[key] = result
        if self._max_size is not None:
            while len(self._cache) > self._max_size:
                oldest, _ = self._cache.popitem(last=False)
                self._detailed_cache.pop(oldest, None)
        return result

    # -- Cache key -----------------------------------------------------------

    def _cache_key(self, idea: Idea) -> str:
        signature_fn = getattr(self._simulator, "effective_signature", None)
        if callable(signature_fn):
            payload: dict[str, Any] = {"config": self._config_key, "signature": signature_fn(idea)}
        else:
            payload = {"config": self._config_key, "idea": idea.to_dict()}
        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()

    # -- Introspection --------------------------------------------------------

    @property
    def cache_size(self) -> int:
        """Number of unique ideas evaluated so far."""
        return len(self._cache)

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        """Number of real simulator calls (cache misses)."""
        return self._misses

    @property
    def hit_rate(self) -> float:
        """Fraction of requests served from the cache."""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def max_size(self) -> int | None:
        """Configured LRU capacity (``None`` = unbounded)."""
        return self._max_size

    def stats(self) -> str:
        """Return a one-line cache summary."""
        capacity = "unbounded" if self._max_size is None else str(self._max_size)
        return (
            f"Cache: {self.cache_size}/{capacity} entries | "
            f"Hits: {self._hits} | Misses (real simulations): {self._misses} | "
            f"Hit rate: {self.hit_rate:.1%}"
        )

    def clear(self) -> None:
        """Drop all cached results and reset the counters."""
        self._cache.clear()
        self._detailed_cache.clear()
        self._hits = 0
        self._misses = 0
