"""
Абстрактные интерфейсы GIDE.
Определяют контракт для любой задачи оптимизации.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict


class Idea(ABC):
    """
    Абстрактное решение (идея) в пространстве поиска.
    
    Каждая идея — это точка в пространстве параметров задачи.
    """

    @abstractmethod
    def clone(self) -> "Idea":
        """Создаёт глубокую копию идеи."""
        ...

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Сериализует идею в словарь (для кеширования и JSON-экспорта)."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.to_dict()})"


class IdeaGenerator(ABC):
    """
    Генератор идей: создаёт начальные решения и их улучшения.
    
    Три режима генерации позволяют GIDE исследовать пространство:
    - широко (initial), локально (improvement), глобально (mutation).
    """

    @abstractmethod
    def generate_initial(self) -> "Idea":
        """Генерирует случайную начальную идею."""
        ...

    @abstractmethod
    def generate_improvement(self, parent: "Idea") -> "Idea":
        """
        Генерирует улучшение родительской идеи.
        Небольшое изменение одного-двух параметров.
        """
        ...

    @abstractmethod
    def generate_random_mutation(self, parent: "Idea") -> "Idea":
        """
        Генерирует мутацию: радикальное изменение для выхода из локального оптимума.
        Может вернуть полностью случайную идею или сильно изменить один параметр.
        """
        ...


class Simulator(ABC):
    """
    Симулятор: оценивает качество идеи и возвращает KPI.
    
    KPI = числовая оценка качества идеи.
    По умолчанию GIDE минимизирует KPI (меньше = лучше).
    """

    @abstractmethod
    def evaluate(self, idea: "Idea") -> float:
        """
        Оценивает идею и возвращает KPI.
        
        Args:
            idea: Идея для оценки.
            
        Returns:
            KPI как вещественное число. Меньше = лучше (при minimize=True).
        """
        ...
