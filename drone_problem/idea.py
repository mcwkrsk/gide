"""
Идея (решение) для задачи роя дронов — набор тактических параметров.
"""
import copy
from typing import Any, Dict

from gide.interfaces import Idea


class DroneIdea(Idea):
    """
    Тактика роя дронов, описываемая словарём параметров.
    
    Параметры определены в drone_problem/config.py → PARAM_RANGES.
    
    Attributes:
        params: Словарь тактических параметров (имя → значение).
    """

    def __init__(self, params: Dict[str, Any]) -> None:
        """
        Args:
            params: Словарь параметров тактики.
        """
        self.params: Dict[str, Any] = params

    def clone(self) -> "DroneIdea":
        """Создаёт глубокую копию идеи."""
        return DroneIdea(copy.deepcopy(self.params))

    def to_dict(self) -> Dict[str, Any]:
        """Возвращает словарь параметров (для сериализации и хеширования)."""
        return copy.deepcopy(self.params)

    @property
    def total_drones(self) -> int:
        """Общее количество дронов в тактике."""
        return self.params.get("num_scout_drones", 0) + self.params.get("attack_drones", 0)

    def __repr__(self) -> str:
        lines = ["DroneIdea("]
        for k, v in self.params.items():
            lines.append(f"  {k}={v!r},")
        lines.append(")")
        return "\n".join(lines)
