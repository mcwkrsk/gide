"""
Генератор идей для задачи роя дронов.
Реализует три стратегии порождения решений: начальную, улучшение, мутацию.
"""
import random
from typing import Any, Dict, List, Tuple, Union

from gide.interfaces import IdeaGenerator
from .idea import DroneIdea
from .config import PARAM_RANGES


class DroneIdeaGenerator(IdeaGenerator):
    """
    Генератор тактик роя дронов.
    
    Работает с тремя типами параметров:
    - Целочисленный диапазон: (int, int)
    - Непрерывный диапазон: (float, float)
    - Категориальный: [вариант, ...]
    
    Args:
        param_ranges: Словарь диапазонов параметров (из config.py).
        improvement_step_fraction: Шаг улучшения как доля от диапазона (5-10%).
    """

    def __init__(
        self,
        param_ranges: Dict[str, Any] = None,
        improvement_step_fraction: float = 0.08,
    ) -> None:
        self.param_ranges = param_ranges or PARAM_RANGES
        self.improvement_step_fraction = improvement_step_fraction

        # Кешируем тип каждого параметра
        self._param_types: Dict[str, str] = {}
        for name, spec in self.param_ranges.items():
            if isinstance(spec, list):
                self._param_types[name] = "categorical"
            elif isinstance(spec[0], int) and isinstance(spec[1], int):
                self._param_types[name] = "integer"
            else:
                self._param_types[name] = "continuous"

    # ------------------------------------------------------------------
    # Реализация интерфейса IdeaGenerator
    # ------------------------------------------------------------------

    def generate_initial(self) -> DroneIdea:
        """Генерирует случайную тактику из всего пространства параметров."""
        params = {name: self._sample_random(name) for name in self.param_ranges}
        return DroneIdea(params)

    def generate_improvement(self, parent: DroneIdea) -> DroneIdea:
        """
        Генерирует небольшое улучшение родительской тактики.
        
        Выбирает один случайный параметр и слегка изменяет его:
        - Категориальный: сдвигает на один шаг по списку вариантов.
        - Целочисленный: ±1.
        - Непрерывный: ±(5-10% от диапазона).
        """
        child = parent.clone()
        param_name = random.choice(list(self.param_ranges.keys()))
        child.params[param_name] = self._small_step(
            param_name, parent.params[param_name]
        )
        return child

    def generate_random_mutation(self, parent: DroneIdea) -> DroneIdea:
        """
        Генерирует мутацию для выхода из локального оптимума.
        
        50% — полностью случайная тактика.
        50% — один параметр заменяется случайным значением из всего диапазона.
        """
        if random.random() < 0.5:
            # Полный сброс
            return self.generate_initial()
        else:
            # Сильное изменение одного параметра
            child = parent.clone()
            param_name = random.choice(list(self.param_ranges.keys()))
            child.params[param_name] = self._sample_random(param_name)
            return child

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    def _sample_random(self, param_name: str) -> Any:
        """Возвращает случайное значение параметра из полного диапазона."""
        spec = self.param_ranges[param_name]
        ptype = self._param_types[param_name]

        if ptype == "categorical":
            return random.choice(spec)
        elif ptype == "integer":
            lo, hi = spec
            return random.randint(lo, hi)
        else:  # continuous
            lo, hi = spec
            return round(random.uniform(lo, hi), 2)

    def _small_step(self, param_name: str, current_value: Any) -> Any:
        """Выполняет малый шаг изменения параметра."""
        spec = self.param_ranges[param_name]
        ptype = self._param_types[param_name]

        if ptype == "categorical":
            idx = spec.index(current_value)
            # Случайный соседний вариант (wraparound)
            delta = random.choice([-1, 1])
            new_idx = (idx + delta) % len(spec)
            return spec[new_idx]

        elif ptype == "integer":
            lo, hi = spec
            delta = random.choice([-1, 1])
            return max(lo, min(hi, current_value + delta))

        else:  # continuous
            lo, hi = spec
            step = (hi - lo) * random.uniform(
                self.improvement_step_fraction * 0.5,
                self.improvement_step_fraction * 1.5,
            )
            delta = random.choice([-1, 1]) * step
            return round(max(lo, min(hi, current_value + delta)), 2)
