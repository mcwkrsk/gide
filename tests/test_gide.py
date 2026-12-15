"""Unit tests for the GIDE core algorithm and caching wrapper."""

import random

from gide import GIDE, CachingSimulator
from gide.interfaces import Idea, IdeaGenerator, Simulator


# ---------------------------------------------------------------------------
# One-dimensional toy problem: minimise f(x) = x**2
# ---------------------------------------------------------------------------

class ScalarIdea(Idea):
    """An idea holding a single float x."""

    def __init__(self, x: float):
        self.x = x

    def clone(self) -> "ScalarIdea":
        return ScalarIdea(self.x)

    def to_dict(self):
        return {"x": self.x}


class ScalarGenerator(IdeaGenerator):
    """Random scalar generator with its own seeded RNG."""

    def __init__(self, lo=-10.0, hi=10.0, seed=None):
        self.lo = lo
        self.hi = hi
        self._rng = random.Random(seed)

    def generate_initial(self) -> ScalarIdea:
        return ScalarIdea(self._rng.uniform(self.lo, self.hi))

    def generate_improvement(self, parent: ScalarIdea) -> ScalarIdea:
        delta = self._rng.uniform(0.1, 0.5) * self._rng.choice([-1, 1])
        return ScalarIdea(max(self.lo, min(self.hi, parent.x + delta)))

    def generate_random_mutation(self, parent: ScalarIdea) -> ScalarIdea:
        return self.generate_initial()


class QuadraticSimulator(Simulator):
    """KPI = x**2; minimum 0 at x = 0."""

    def __init__(self):
        self.call_count = 0

    def evaluate(self, idea: ScalarIdea) -> float:
        self.call_count += 1
        return idea.x ** 2


class FixedSimulator(Simulator):
    """Constant-fitness simulator for cache tests."""

    def __init__(self, value: float):
        self.value = value
        self.call_count = 0

    def evaluate(self, idea: Idea) -> float:
        self.call_count += 1
        return self.value


def make_gide(gen, sim, seed=0, **overrides):
    params = dict(
        num_initial_ideas=6,
        max_deepening_depth=10,
        mutation_probability=0.1,
        num_children_per_step=5,
        maximize_kpi=False,
        verbose=False,
        rng=random.Random(seed),
    )
    params.update(overrides)
    return GIDE(generator=gen, simulator=sim, **params)


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

class TestGIDEBasic:
    def test_gide_minimizes_quadratic(self):
        gen = ScalarGenerator(seed=42)
        sim = QuadraticSimulator()
        best = make_gide(gen, sim, seed=42).run()
        assert sim.evaluate(best) < 1.0

    def test_gide_improves_over_initial_median(self):
        probe = ScalarGenerator(seed=7)
        initial_kpis = sorted(probe.generate_initial().x ** 2 for _ in range(5))
        median_initial = initial_kpis[len(initial_kpis) // 2]

        gen = ScalarGenerator(seed=7)
        sim = QuadraticSimulator()
        best = make_gide(gen, sim, seed=7, num_initial_ideas=5, max_deepening_depth=5).run()
        assert sim.evaluate(best) <= median_initial

    def test_convergence_curve_length_matches_history(self):
        gide = make_gide(
            ScalarGenerator(seed=0), QuadraticSimulator(),
            num_initial_ideas=4, max_deepening_depth=3, num_children_per_step=3,
        )
        gide.run()
        assert len(gide.get_convergence_curve()) == len(gide.evaluation_history)
        assert gide.evaluations_used == len(gide.evaluation_history)

    def test_convergence_curve_is_monotone_when_minimising(self):
        gide = make_gide(ScalarGenerator(seed=1), QuadraticSimulator(), num_initial_ideas=4)
        gide.run()
        curve = gide.get_convergence_curve()
        assert all(curve[i] <= curve[i - 1] + 1e-9 for i in range(1, len(curve)))

    def test_convergence_curve_is_monotone_when_maximising(self):
        class NegQuadSim(Simulator):
            def evaluate(self, idea):
                return -(idea.x ** 2)

        gide = make_gide(
            ScalarGenerator(seed=2), NegQuadSim(), num_initial_ideas=4, maximize_kpi=True,
        )
        gide.run()
        curve = gide.get_convergence_curve()
        assert all(curve[i] >= curve[i - 1] - 1e-9 for i in range(1, len(curve)))

    def test_maximize_mode(self):
        class NegQuadSim(Simulator):
            def evaluate(self, idea):
                return -(idea.x ** 2)

        gen = ScalarGenerator(lo=-10.0, hi=10.0, seed=42)
        sim = NegQuadSim()
        best = make_gide(gen, sim, seed=42, maximize_kpi=True, max_deepening_depth=8).run()
        # Maximum of -(x^2) is 0 at x = 0; the search should get close.
        assert sim.evaluate(best) >= -10.0

    def test_gide_with_fixed_simulator(self):
        gide = make_gide(
            ScalarGenerator(seed=99), FixedSimulator(5.0),
            num_initial_ideas=4, max_deepening_depth=2,
        )
        assert gide.run() is not None
        assert gide.best_fitness == 5.0


# ---------------------------------------------------------------------------
# Budget, target, and validation
# ---------------------------------------------------------------------------

class TestGIDEBudget:
    def test_evaluation_budget_is_respected(self):
        gide = make_gide(
            ScalarGenerator(seed=3), QuadraticSimulator(),
            num_initial_ideas=8, max_evaluations=25,
        )
        best = gide.run()
        assert best is not None
        assert gide.evaluations_used <= 25

    def test_budget_of_one(self):
        gide = make_gide(
            ScalarGenerator(seed=3), QuadraticSimulator(),
            num_initial_ideas=8, max_evaluations=1,
        )
        gide.run()
        assert gide.evaluations_used == 1

    def test_target_fitness_stops_early(self):
        # A target above every possible fitness is reached after the
        # initial sample, so no deepening/restart evaluations may follow.
        gide = make_gide(
            ScalarGenerator(seed=4), QuadraticSimulator(),
            num_initial_ideas=5, target_fitness=1e18,
        )
        gide.run()
        assert gide.evaluations_used == 5

    def test_reproducible_with_seeded_rng(self):
        def run_once():
            gen = ScalarGenerator(seed=11)
            sim = QuadraticSimulator()
            gide = make_gide(gen, sim, seed=11, num_initial_ideas=5)
            return sim.evaluate(gide.run()), list(gide.evaluation_history)

        fitness_a, history_a = run_once()
        fitness_b, history_b = run_once()
        assert fitness_a == fitness_b
        assert history_a == history_b

    def test_invalid_parameters_raise(self):
        import pytest

        gen, sim = ScalarGenerator(), QuadraticSimulator()
        with pytest.raises(ValueError):
            GIDE(gen, sim, num_initial_ideas=0)
        with pytest.raises(ValueError):
            GIDE(gen, sim, max_evaluations=0)
        with pytest.raises(ValueError):
            GIDE(gen, sim, mutation_probability=1.5)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestCachingSimulator:
    def test_repeated_evaluation_hits_cache(self):
        base_sim = FixedSimulator(42.0)
        cached = CachingSimulator(base_sim)
        idea = ScalarIdea(3.14)

        assert cached.evaluate(idea) == 42.0
        assert base_sim.call_count == 1
        assert cached.evaluate(idea) == 42.0
        assert base_sim.call_count == 1
        assert cached.hit_rate > 0
        assert cached.misses == 1
        assert cached.cache_size == 1

    def test_clear_resets_cache(self):
        base_sim = FixedSimulator(1.0)
        cached = CachingSimulator(base_sim)
        idea = ScalarIdea(1.0)
        cached.evaluate(idea)
        cached.clear()
        assert cached.cache_size == 0
        assert cached.hit_rate == 0.0
        cached.evaluate(idea)
        assert base_sim.call_count == 2
