"""
Модульные тесты для алгоритма GIDE.
"""
import copy
import random
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gide import GIDE, CachingSimulator
from gide.interfaces import Idea, IdeaGenerator, Simulator


# ---------------------------------------------------------------------------
# Простая одномерная задача: минимизация f(x) = x^2
# ---------------------------------------------------------------------------

class ScalarIdea(Idea):
    """Идея — одно вещественное число x."""
    def __init__(self, x: float):
        self.x = x

    def clone(self) -> "ScalarIdea":
        return ScalarIdea(self.x)

    def to_dict(self):
        return {"x": self.x}


class ScalarGenerator(IdeaGenerator):
    """Генератор для скалярной задачи."""
    def __init__(self, lo=-10.0, hi=10.0):
        self.lo = lo
        self.hi = hi

    def generate_initial(self) -> ScalarIdea:
        return ScalarIdea(random.uniform(self.lo, self.hi))

    def generate_improvement(self, parent: ScalarIdea) -> ScalarIdea:
        delta = random.uniform(0.1, 0.5) * random.choice([-1, 1])
        new_x = max(self.lo, min(self.hi, parent.x + delta))
        return ScalarIdea(new_x)

    def generate_random_mutation(self, parent: ScalarIdea) -> ScalarIdea:
        return self.generate_initial()


class QuadraticSimulator(Simulator):
    """Симулятор: KPI = x^2 (минимум в x=0, KPI=0)."""
    def __init__(self):
        self.call_count = 0

    def evaluate(self, idea: ScalarIdea) -> float:
        self.call_count += 1
        return idea.x ** 2


class FixedSimulator(Simulator):
    """Симулятор с фиксированным возвратом для тестирования кеша."""
    def __init__(self, value: float):
        self.value = value
        self.call_count = 0

    def evaluate(self, idea: Idea) -> float:
        self.call_count += 1
        return self.value


# ---------------------------------------------------------------------------
# Тесты
# ---------------------------------------------------------------------------

class TestGIDEBasic:
    """Базовые тесты алгоритма GIDE."""

    def test_gide_minimizes_quadratic(self):
        """GIDE должен найти решение близкое к x=0 (минимум x^2)."""
        random.seed(42)
        gen = ScalarGenerator()
        sim = QuadraticSimulator()
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=6,
            max_deepening_depth=10,
            mutation_probability=0.1,
            num_children_per_step=5,
            maximize_kpi=False,
            verbose=False,
        )
        best = gide.run()
        best_kpi = sim.evaluate(best)
        # Должны значительно снизить KPI от начального (~33 в среднем) до < 1
        assert best_kpi < 1.0, f"KPI={best_kpi:.4f} слишком велик"

    def test_gide_improves_over_initial(self):
        """GIDE должен возвращать лучший результат, чем медиана начальных идей."""
        random.seed(7)
        gen = ScalarGenerator()
        sim = QuadraticSimulator()
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=5,
            max_deepening_depth=5,
            verbose=False,
        )

        # Запомним начальные идеи
        initial_kpis = [sim.evaluate(gen.generate_initial()) for _ in range(5)]
        median_initial = sorted(initial_kpis)[len(initial_kpis) // 2]

        random.seed(7)
        best = gide.run()
        final_kpi = sim.evaluate(best)

        assert final_kpi <= median_initial, (
            f"GIDE не улучшил результат: {final_kpi:.3f} > {median_initial:.3f}"
        )

    def test_convergence_curve_length(self):
        """Кривая сходимости должна иметь длину, равную числу симуляций."""
        random.seed(0)
        gen = ScalarGenerator()
        sim = QuadraticSimulator()
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=4,
            max_deepening_depth=3,
            num_children_per_step=3,
            verbose=False,
        )
        gide.run()
        curve = gide.get_convergence_curve()
        assert len(curve) == len(gide.evaluation_history)

    def test_convergence_curve_is_monotone(self):
        """Кривая сходимости должна быть не возрастающей (лучшие значения не ухудшаются)."""
        random.seed(1)
        gen = ScalarGenerator()
        sim = QuadraticSimulator()
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=4,
            max_deepening_depth=4,
            verbose=False,
        )
        gide.run()
        curve = gide.get_convergence_curve()
        for i in range(1, len(curve)):
            assert curve[i] <= curve[i - 1] + 1e-9, (
                f"Кривая не монотонна: curve[{i-1}]={curve[i-1]:.4f}, curve[{i}]={curve[i]:.4f}"
            )

    def test_fixed_simulator_caching(self):
        """CachingSimulator не должен вызывать базовый симулятор для одинаковых идей."""
        gen = ScalarGenerator()
        base_sim = FixedSimulator(42.0)
        cached = CachingSimulator(base_sim)

        idea = ScalarIdea(3.14)

        # Первый вызов — должен обратиться к базовому
        result1 = cached.evaluate(idea)
        assert result1 == 42.0
        assert base_sim.call_count == 1

        # Второй вызов — из кеша
        result2 = cached.evaluate(idea)
        assert result2 == 42.0
        assert base_sim.call_count == 1  # не увеличился

        assert cached.hit_rate > 0

    def test_gide_with_fixed_simulator(self):
        """GIDE должен корректно работать, когда все KPI одинаковы."""
        random.seed(99)
        gen = ScalarGenerator()
        sim = FixedSimulator(5.0)
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=4,
            max_deepening_depth=2,
            verbose=False,
        )
        best = gide.run()
        assert best is not None

    def test_maximize_mode(self):
        """GIDE в режиме максимизации должен искать максимум."""
        random.seed(42)

        class NegQuadSim(Simulator):
            def evaluate(self, idea):
                return -(idea.x ** 2)  # максимум в крайних точках

        gen = ScalarGenerator(lo=-10.0, hi=10.0)
        sim = NegQuadSim()
        gide = GIDE(
            generator=gen,
            simulator=sim,
            num_initial_ideas=6,
            max_deepening_depth=8,
            maximize_kpi=True,
            verbose=False,
        )
        best = gide.run()
        best_kpi = sim.evaluate(best)
        # Максимум -(x^2) = 0 при x=0, но при ±10 = -100
        # Мы ищем максимум (ближе к 0), т.е. x ближе к 0
        assert best_kpi >= -10.0, f"KPI={best_kpi} слишком мал для режима максимизации"
