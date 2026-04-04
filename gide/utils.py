"""
Вспомогательные утилиты для GIDE.
"""
from typing import List, Tuple, TypeVar

T = TypeVar("T")


def is_better(a: float, b: float, maximize: bool) -> bool:
    """
    Сравнивает два значения KPI с учётом направления оптимизации.
    
    Args:
        a: Новое значение KPI.
        b: Текущее лучшее значение KPI.
        maximize: Если True — ищем максимум, иначе — минимум.
        
    Returns:
        True, если a лучше b.
    """
    return a > b if maximize else a < b


def best_of(items: List[Tuple[T, float]], maximize: bool) -> Tuple[T, float]:
    """
    Находит лучший элемент из списка (идея, KPI).
    
    Args:
        items: Список пар (идея, KPI).
        maximize: Направление оптимизации.
        
    Returns:
        Пара (лучшая_идея, лучший_KPI).
    """
    return max(items, key=lambda x: x[1]) if maximize else min(items, key=lambda x: x[1])


def sort_ideas(items: List[Tuple[T, float]], maximize: bool) -> List[Tuple[T, float]]:
    """
    Сортирует идеи по KPI (лучшие первыми).
    
    Args:
        items: Список пар (идея, KPI).
        maximize: Направление оптимизации.
        
    Returns:
        Отсортированный список.
    """
    return sorted(items, key=lambda x: x[1], reverse=maximize)
