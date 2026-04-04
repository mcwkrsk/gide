"""
Кеширующая обёртка для симулятора.
Предотвращает повторные дорогостоящие симуляции одинаковых идей.
"""
import hashlib
import json
from typing import Dict

from .interfaces import Idea, Simulator


class CachingSimulator(Simulator):
    """
    Декоратор-кеш для любого Simulator.
    
    Кешируёт результаты evaluate() на основе хеша идеи.
    Позволяет значительно ускорить работу алгоритма за счёт
    исключения повторных симуляций одинаковых конфигураций.
    
    Example:
        base_sim = DroneSimulator()
        cached_sim = CachingSimulator(base_sim)
        # Первый вызов — симуляция
        kpi = cached_sim.evaluate(idea)
        # Повторный вызов с той же идеей — из кеша (мгновенно)
        kpi = cached_sim.evaluate(idea)
    """

    def __init__(self, simulator: Simulator) -> None:
        """
        Args:
            simulator: Базовый симулятор, результаты которого кешируются.
        """
        self._simulator = simulator
        self._cache: Dict[str, float] = {}
        self._hits = 0
        self._misses = 0

    def evaluate(self, idea: Idea) -> float:
        """
        Возвращает KPI идеи. При повторном запросе — из кеша.
        
        Args:
            idea: Идея для оценки.
            
        Returns:
            Кешированный или свежевычисленный KPI.
        """
        key = self._hash_idea(idea)
        if key in self._cache:
            self._hits += 1
            return self._cache[key]

        self._misses += 1
        result = self._simulator.evaluate(idea)
        self._cache[key] = result
        return result

    @staticmethod
    def _hash_idea(idea: Idea) -> str:
        """Создаёт стабильный хеш идеи на основе её словарного представления."""
        serialized = json.dumps(idea.to_dict(), sort_keys=True, default=str)
        return hashlib.md5(serialized.encode()).hexdigest()

    @property
    def cache_size(self) -> int:
        """Количество закешированных уникальных идей."""
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        """Доля запросов, обслуженных из кеша."""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def stats(self) -> str:
        """Возвращает строку со статистикой кеша."""
        return (
            f"Cache: {self.cache_size} entries | "
            f"Hits: {self._hits} | Misses: {self._misses} | "
            f"Hit rate: {self.hit_rate:.1%}"
        )

    def clear(self) -> None:
        """Очищает кеш и сбрасывает счётчики."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
