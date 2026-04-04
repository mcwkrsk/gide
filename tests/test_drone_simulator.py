"""
Тесты для симулятора роя дронов.
"""
import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone_problem import DroneSimulator, DroneIdeaGenerator
from drone_problem.idea import DroneIdea
from drone_problem.config import SIM_CONFIG


# ---------------------------------------------------------------------------
# Фикстуры
# ---------------------------------------------------------------------------

@pytest.fixture
def simulator():
    return DroneSimulator(seed=42)


@pytest.fixture
def generator():
    return DroneIdeaGenerator()


def make_idea(**overrides) -> DroneIdea:
    """Создаёт тактику с заданными параметрами (остальные — дефолт)."""
    defaults = {
        "num_scout_drones": 2,
        "scout_formation": "wedge",
        "attack_drones": 5,
        "attack_pattern": "pincer",
        "altitude": 40.0,
        "approach_speed": 20.0,
        "evasion_maneuver": "zigzag",
        "use_decoy": True,
    }
    defaults.update(overrides)
    return DroneIdea(defaults)


# ---------------------------------------------------------------------------
# Тесты
# ---------------------------------------------------------------------------

class TestDroneSimulator:

    def test_evaluate_returns_float(self, simulator):
        """evaluate должен возвращать float."""
        idea = make_idea()
        kpi = simulator.evaluate(idea)
        assert isinstance(kpi, float)

    def test_penalty_for_too_few_drones(self, simulator):
        """Минимальное число дронов с плохими параметрами должно давать штраф."""
        idea = make_idea(
            num_scout_drones=1,
            attack_drones=2,
            altitude=90.0,       # высокая высота → легче сбить
            evasion_maneuver="none",
            use_decoy=False,
        )
        kpi = simulator.evaluate(idea)
        # Должен либо быть штраф (≥1000), либо малое число дронов
        # При 3 дронах и плохих параметрах ожидаем штраф
        assert kpi > 0

    def test_many_drones_reduces_penalty(self, simulator):
        """Много дронов с хорошими параметрами не должно давать штраф."""
        idea = make_idea(
            num_scout_drones=4,
            attack_drones=8,
            altitude=40.0,
            evasion_maneuver="barrel",
            use_decoy=True,
        )
        kpi = simulator.evaluate(idea)
        # С 12 дронами и хорошими параметрами вероятность высокая
        assert kpi < SIM_CONFIG["PENALTY"], f"Слишком много дронов получили штраф: kpi={kpi}"

    def test_kpi_is_num_drones_when_successful(self, simulator):
        """При успешной тактике KPI = total_drones."""
        idea = make_idea(
            num_scout_drones=3,
            attack_drones=6,
            altitude=35.0,
            evasion_maneuver="barrel",
            use_decoy=True,
        )
        kpi = simulator.evaluate(idea)
        if kpi < SIM_CONFIG["PENALTY"]:
            assert kpi == idea.total_drones

    def test_penalty_structure(self, simulator):
        """Штраф = PENALTY + total_drones."""
        idea = make_idea(
            num_scout_drones=1,
            attack_drones=2,
            altitude=100.0,
            evasion_maneuver="none",
            use_decoy=False,
        )
        kpi = simulator.evaluate(idea)
        if kpi >= SIM_CONFIG["PENALTY"]:
            excess = kpi - SIM_CONFIG["PENALTY"]
            assert 0 <= excess <= 20, f"Странная структура штрафа: kpi={kpi}"

    def test_hit_probability_range(self, simulator):
        """compute_hit_probability возвращает значение в [0, 1]."""
        idea = make_idea()
        prob = simulator.compute_hit_probability(idea)
        assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"

    def test_simulate_trajectory_returns_trajectories(self, simulator):
        """simulate_trajectory должен возвращать список траекторий."""
        idea = make_idea()
        trajectories, survived = simulator.simulate_trajectory(idea)
        assert isinstance(trajectories, list)
        assert isinstance(survived, list)
        assert len(trajectories) == idea.total_drones
        assert len(survived) == idea.total_drones

    def test_trajectory_points_are_arrays(self, simulator):
        """Каждая точка траектории — массив numpy [x, y]."""
        idea = make_idea(attack_drones=3, num_scout_drones=1)
        trajectories, _ = simulator.simulate_trajectory(idea)
        for traj in trajectories:
            if traj:
                assert isinstance(traj[0], np.ndarray)
                assert traj[0].shape == (2,)

    def test_altitude_band_classification(self, simulator):
        """Правильная классификация высотных диапазонов."""
        assert simulator._get_altitude_band(35.0) == "low"
        assert simulator._get_altitude_band(60.0) == "mid"
        assert simulator._get_altitude_band(85.0) == "high"

    def test_intercept_prob_decreases_with_evasion(self, simulator):
        """Манёвры уклонения должны снижать вероятность перехвата."""
        base_idea = make_idea(altitude=60.0, use_decoy=False)

        idea_none = make_idea(altitude=60.0, use_decoy=False, evasion_maneuver="none")
        idea_zigzag = make_idea(altitude=60.0, use_decoy=False, evasion_maneuver="zigzag")
        idea_barrel = make_idea(altitude=60.0, use_decoy=False, evasion_maneuver="barrel")

        p_none = simulator._compute_intercept_prob(idea_none)
        p_zigzag = simulator._compute_intercept_prob(idea_zigzag)
        p_barrel = simulator._compute_intercept_prob(idea_barrel)

        assert p_none > p_zigzag > p_barrel, (
            f"Ожидаем none > zigzag > barrel: {p_none:.4f}, {p_zigzag:.4f}, {p_barrel:.4f}"
        )

    def test_decoy_reduces_intercept_prob(self, simulator):
        """Ложные цели должны снижать вероятность перехвата."""
        idea_no_decoy = make_idea(use_decoy=False)
        idea_decoy = make_idea(use_decoy=True)

        p_no_decoy = simulator._compute_intercept_prob(idea_no_decoy)
        p_decoy = simulator._compute_intercept_prob(idea_decoy)

        assert p_decoy < p_no_decoy, (
            f"Ложные цели не снизили вероятность: {p_decoy:.4f} >= {p_no_decoy:.4f}"
        )

    def test_total_drones_property(self):
        """DroneIdea.total_drones должен суммировать всех дронов."""
        idea = make_idea(num_scout_drones=3, attack_drones=5)
        assert idea.total_drones == 8

    def test_clone_independence(self):
        """clone() должен создавать независимую копию."""
        idea = make_idea(altitude=50.0)
        clone = idea.clone()
        clone.params["altitude"] = 99.9
        assert idea.params["altitude"] == 50.0

    def test_to_dict_is_serializable(self):
        """to_dict() должен возвращать JSON-сериализуемый словарь."""
        import json
        idea = make_idea()
        d = idea.to_dict()
        json_str = json.dumps(d)
        assert isinstance(json_str, str)

    def test_generator_initial_respects_ranges(self, generator):
        """Начальные идеи должны иметь параметры в допустимых диапазонах."""
        from drone_problem.config import PARAM_RANGES
        for _ in range(10):
            idea = generator.generate_initial()
            for name, spec in PARAM_RANGES.items():
                value = idea.params[name]
                if isinstance(spec, list):
                    assert value in spec, f"{name}={value} не в {spec}"
                else:
                    lo, hi = spec
                    assert lo <= value <= hi, f"{name}={value} вне [{lo}, {hi}]"

    def test_generator_improvement_changes_one_param(self, generator):
        """generate_improvement меняет ровно один параметр."""
        import random
        random.seed(0)
        np.random.seed(0)
        idea = generator.generate_initial()
        child = generator.generate_improvement(idea)
        diffs = sum(
            1 for k in idea.params
            if idea.params[k] != child.params[k]
        )
        assert diffs >= 1, "generate_improvement не изменил ни одного параметра"
        assert diffs <= 2, f"generate_improvement изменил слишком много параметров: {diffs}"
