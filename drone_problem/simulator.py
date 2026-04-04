"""
Симулятор боевого применения роя дронов.

Модель:
- 2D поле, цель в (0, 0)
- Дроны стартуют с окружности радиуса START_RADIUS
- Движение к цели с заданной скоростью и высотой
- ПВО перехватывает дроны в зоне обнаружения с вероятностью, зависящей
  от высоты, манёвра и наличия ложных целей
- Цель поражена, если хотя бы один дрон достиг неё живым
- KPI = число дронов, если вероятность ≥ 0.95, иначе PENALTY + число дронов
"""
import numpy as np
from typing import Dict, List, Optional, Tuple

from gide.interfaces import Simulator
from .idea import DroneIdea
from .config import SIM_CONFIG


class DroneSimulator(Simulator):
    """
    Симулятор 2D-боя роя дронов против системы ПВО.
    
    Использует метод Монте-Карло (100 прогонов) для оценки
    вероятности поражения цели.
    
    Args:
        config: Словарь настроек симулятора (из config.SIM_CONFIG).
        seed: Зерно генератора случайных чисел для воспроизводимости.
    """

    def __init__(
        self,
        config: Dict = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or SIM_CONFIG
        self.rng = np.random.RandomState(seed)

        # Предвычисляем модификаторы для скорости
        self._evasion_mods: Dict[str, float] = self.cfg["EVASION_MODIFIERS"]
        self._altitude_mods: Dict[str, float] = self.cfg["ALTITUDE_MODIFIERS"]
        self._altitude_bands = self.cfg["ALTITUDE_FACTOR"]

    def evaluate(self, idea: DroneIdea) -> float:
        """
        Оценивает тактику методом Монте-Карло.
        
        Args:
            idea: Тактика роя дронов.
            
        Returns:
            KPI = кол-во дронов, если P(успех) ≥ 0.95,
                  иначе PENALTY + кол-во дронов.
        """
        p = self.params
        num_drones = idea.total_drones
        intercept_prob = self._compute_intercept_prob(idea)

        successes = 0
        n_runs = self.cfg["NUM_MONTE_CARLO_RUNS"]

        for _ in range(n_runs):
            if self._simulate_once(idea, intercept_prob):
                successes += 1

        hit_probability = successes / n_runs

        if hit_probability >= self.cfg["SUCCESS_THRESHOLD"]:
            return float(num_drones)
        else:
            return self.cfg["PENALTY"] + float(num_drones)

    @property
    def params(self):
        return self.cfg

    def simulate_trajectory(
        self, idea: DroneIdea
    ) -> Tuple[List[np.ndarray], List[bool]]:
        """
        Запускает одну симуляцию и возвращает траектории дронов.
        
        Args:
            idea: Тактика роя.
            
        Returns:
            (trajectories, survived) — траектории и флаги выживания.
        """
        intercept_prob = self._compute_intercept_prob(idea)
        return self._simulate_once(idea, intercept_prob, record_traj=True)

    # ------------------------------------------------------------------
    # Внутренние методы
    # ------------------------------------------------------------------

    def _compute_intercept_prob(self, idea: DroneIdea) -> float:
        """
        Вычисляет вероятность перехвата дрона за один шаг симуляции.
        
        Зависит от:
        - Базовой вероятности перехвата
        - Высоты полёта (ниже → труднее сбить)
        - Манёвра уклонения
        - Наличия ложных целей
        """
        base = self.cfg["BASE_INTERCEPT_PROB"]
        p = idea.params

        # Модификатор высоты
        alt = p["altitude"]
        alt_band = self._get_altitude_band(alt)
        alt_mod = self._altitude_mods[alt_band]

        # Модификатор манёвра
        ev_mod = self._evasion_mods.get(p["evasion_maneuver"], 1.0)

        # Модификатор ложных целей
        decoy_mod = self.cfg["DECOY_MODIFIER"] if p["use_decoy"] else 1.0

        return base * alt_mod * ev_mod * decoy_mod

    def _simulate_once(
        self,
        idea: DroneIdea,
        intercept_prob: float,
        record_traj: bool = False,
    ):
        """
        Выполняет одну симуляцию атаки.
        
        Args:
            idea: Тактика.
            intercept_prob: Вероятность перехвата за шаг.
            record_traj: Если True — возвращает траектории (для визуализации).
            
        Returns:
            Если record_traj=False: True если цель поражена, False иначе.
            Если record_traj=True: (trajectories, survived_flags).
        """
        p = idea.params
        num_drones = idea.total_drones
        speed = p["approach_speed"]
        dt = self.cfg["DT"]
        target_r = self.cfg["TARGET_HIT_RADIUS"]
        detect_r = self.cfg["DETECTION_RADIUS"]
        max_steps = self.cfg["SIMULATION_STEPS"]

        # Начальные позиции дронов на окружности
        angles = np.linspace(0, 2 * np.pi, num_drones, endpoint=False)
        start_r = self.cfg["START_RADIUS"]

        # Добавляем немного шума в стартовые позиции
        angles += self.rng.uniform(-0.1, 0.1, num_drones)

        positions = np.column_stack([
            start_r * np.cos(angles),
            start_r * np.sin(angles),
        ])  # shape: (num_drones, 2)

        alive = np.ones(num_drones, dtype=bool)

        # Траектории для визуализации
        trajectories: List[List[np.ndarray]] = [[] for _ in range(num_drones)]
        if record_traj:
            for i in range(num_drones):
                trajectories[i].append(positions[i].copy())

        target = np.array([0.0, 0.0])

        for _ in range(max_steps):
            if not alive.any():
                break

            # Вектор движения к цели
            dirs = target - positions  # (num_drones, 2)
            distances = np.linalg.norm(dirs, axis=1, keepdims=True)  # (num_drones, 1)

            # Нормализуем направление (избегаем деления на 0)
            mask_moving = (distances[:, 0] > target_r) & alive
            dirs_norm = np.zeros_like(dirs)
            dirs_norm[mask_moving] = dirs[mask_moving] / distances[mask_moving]

            # Двигаем живых дронов
            positions[alive] += dirs_norm[alive] * speed * dt

            if record_traj:
                for i in range(num_drones):
                    if alive[i]:
                        trajectories[i].append(positions[i].copy())

            # Проверяем попадание в цель
            dists_to_target = np.linalg.norm(positions - target, axis=1)
            reached = alive & (dists_to_target < target_r)
            if reached.any():
                if record_traj:
                    return trajectories, alive.tolist()
                return True  # Цель поражена

            # ПВО: перехват дронов в зоне обнаружения
            in_range = alive & (dists_to_target < detect_r)
            if in_range.any():
                rolls = self.rng.random(num_drones)
                intercepted = in_range & (rolls < intercept_prob)
                alive &= ~intercepted

        if record_traj:
            return trajectories, alive.tolist()
        return False  # Цель не поражена

    def _get_altitude_band(self, altitude: float) -> str:
        """Определяет категорию высоты полёта."""
        bands = self.cfg["ALTITUDE_FACTOR"]
        for band, (lo, hi) in bands.items():
            if lo <= altitude <= hi:
                return band
        return "mid"

    def compute_hit_probability(self, idea: DroneIdea) -> float:
        """
        Вычисляет вероятность поражения цели (для отчётности).
        
        Args:
            idea: Тактика.
            
        Returns:
            Вероятность от 0 до 1.
        """
        intercept_prob = self._compute_intercept_prob(idea)
        n_runs = self.cfg["NUM_MONTE_CARLO_RUNS"]
        successes = sum(
            1 for _ in range(n_runs)
            if self._simulate_once(idea, intercept_prob)
        )
        return successes / n_runs
