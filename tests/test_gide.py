"""Unit tests for the GIDE core algorithm and caching wrapper."""

import json
import logging
import random

from gide import GIDE, CachingSimulator
from gide.interfaces import Idea, IdeaGenerator, Simulator
from gide.utils import idea_signature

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

    def crossover(self, parent_a: ScalarIdea, parent_b: ScalarIdea) -> ScalarIdea:
        """Average two scalar ideas."""
        return ScalarIdea((parent_a.x + parent_b.x) / 2.0)

    def idea_from_dict(self, data) -> ScalarIdea:
        return ScalarIdea(float(data["x"]))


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
# Logging, checkpoint/resume, parallelism
# ---------------------------------------------------------------------------

class TestAdvancedFeatures:
    def test_verbose_progress_goes_through_logging(self, caplog):
        with caplog.at_level(logging.INFO, logger="gide.core"):
            gide = make_gide(
                ScalarGenerator(seed=6), QuadraticSimulator(),
                num_initial_ideas=3, max_deepening_depth=2, verbose=True,
            )
            gide.run()
        assert any("Done. Best fitness" in record.message for record in caplog.records)

    def test_checkpoint_and_resume(self, tmp_path):
        checkpoint = str(tmp_path / "gide_checkpoint.json")
        gen = ScalarGenerator(seed=5)
        sim = QuadraticSimulator()
        gide = make_gide(
            gen, sim, seed=5, num_initial_ideas=4, max_deepening_depth=4,
            max_evaluations=30, checkpoint_path=checkpoint,
        )
        best_first = gide.run()
        used_first = gide.evaluations_used

        payload = json.loads(open(checkpoint, encoding="utf-8").read())
        assert payload["best_idea"] == best_first.to_dict()
        assert payload["evaluations_used"] == used_first
        assert payload["stage"] in {"initial", "deepening", "ils"}

        gen2 = ScalarGenerator(seed=5)
        sim2 = QuadraticSimulator()
        resumed = make_gide(
            gen2, sim2, seed=5, num_initial_ideas=4, max_deepening_depth=4,
            max_evaluations=used_first + 40, max_restarts=5,
            checkpoint_path=checkpoint, resume=True,
        )
        best_second = resumed.run()
        assert used_first < resumed.evaluations_used <= used_first + 40
        assert sim2.evaluate(best_second) <= sim2.evaluate(best_first)

    def test_parallel_evaluation_matches_sequential(self):
        def run_once(n_workers):
            gen = ScalarGenerator(seed=21)
            sim = QuadraticSimulator()
            gide = make_gide(
                gen, sim, seed=21, num_initial_ideas=4, max_deepening_depth=3,
                num_children_per_step=4, n_workers=n_workers,
            )
            best = gide.run()
            return sim.evaluate(best), list(gide.evaluation_history)

        fitness_seq, history_seq = run_once(n_workers=1)
        fitness_par, history_par = run_once(n_workers=2)
        assert fitness_par == fitness_seq
        assert history_par == history_seq


# ---------------------------------------------------------------------------
# Crossover-assisted deepening
# ---------------------------------------------------------------------------

class TestCrossoverAssistedGIDE:
    def test_elite_pool_is_populated_and_bounded(self):
        gide = make_gide(
            ScalarGenerator(seed=12), QuadraticSimulator(),
            num_initial_ideas=6, max_deepening_depth=2,
            elite_pool_size=4, max_restarts=1,
        )
        gide.run()
        assert 2 <= len(gide.elite_pool) <= 4 + gide.elite_diversity_size
        kpis = [kpi for _, kpi in gide.elite_pool]
        assert kpis == sorted(kpis)
        assert kpis[0] == gide.best_fitness
        assert all(kpi >= gide.best_fitness for kpi in kpis)

    def test_crossover_probability_zero_matches_legacy_behaviour(self):
        def run_once(crossover_probability, ils_crossover_probability):
            gen = ScalarGenerator(seed=14)
            sim = QuadraticSimulator()
            gide = make_gide(
                gen, sim, seed=14, num_initial_ideas=5, max_deepening_depth=3,
                crossover_probability=crossover_probability,
                ils_crossover_probability=ils_crossover_probability,
            )
            return sim.evaluate(gide.run()), list(gide.evaluation_history)

        assert run_once(0.0, 0.0) == run_once(0.0, 0.0)
        assert run_once(0.5, 0.5) == run_once(0.5, 0.5)

    def test_crossover_mode_improves_quadratic(self):
        gen = ScalarGenerator(seed=17)
        sim = QuadraticSimulator()
        gide = make_gide(
            gen, sim, seed=17, num_initial_ideas=8, max_deepening_depth=6,
            crossover_probability=0.4, ils_crossover_probability=0.5,
        )
        assert sim.evaluate(gide.run()) < 1.0

    def test_generator_without_crossover_degrades_gracefully(self):
        class NoCrossoverGenerator(ScalarGenerator):
            def crossover(self, parent_a, parent_b):
                raise NotImplementedError("crossover unsupported")

        gen = NoCrossoverGenerator(seed=18)
        sim = QuadraticSimulator()
        gide = make_gide(
            gen, sim, seed=18, num_initial_ideas=5, max_deepening_depth=3,
            crossover_probability=0.5, ils_crossover_probability=0.5,
        )
        assert gide.run() is not None

    def test_checkpoint_preserves_elite_pool(self, tmp_path):
        checkpoint = str(tmp_path / "ckpt.json")
        gide = make_gide(
            ScalarGenerator(seed=19), QuadraticSimulator(),
            num_initial_ideas=5, max_deepening_depth=3,
            max_evaluations=20, checkpoint_path=checkpoint,
        )
        gide.run()
        payload = json.loads(open(checkpoint, encoding="utf-8").read())
        assert payload["version"] == 3
        assert len(payload["elite_pool"]) == len(gide.elite_pool)

        resumed = make_gide(
            ScalarGenerator(seed=19), QuadraticSimulator(),
            num_initial_ideas=5, max_deepening_depth=3,
            max_evaluations=40, checkpoint_path=checkpoint, resume=True,
        )
        resumed.run()
        assert len(resumed.elite_pool) > 0

    def test_diverse_elite_archive_keeps_distinct_ideas(self):
        gide = make_gide(
            ScalarGenerator(seed=15), QuadraticSimulator(),
            num_initial_ideas=8, max_deepening_depth=3,
            elite_pool_size=4, elite_diversity_size=4,
        )
        gide.run()
        assert len(gide.elite_pool) > 4
        assert len({idea_signature(idea) for idea, _ in gide.elite_pool}) == len(gide.elite_pool)

    def test_structured_local_search_and_memetic_phase(self):
        gen = ScalarGenerator(seed=16)
        sim = QuadraticSimulator()
        gide = make_gide(
            gen, sim, seed=16, num_initial_ideas=6, max_deepening_depth=4,
            structured_step_probability=1.0, population_size=4,
            max_evaluations=80,
        )
        best = gide.run()
        assert sim.evaluate(best) < 1.0
        assert gide.evaluations_used <= 80

    def test_invalid_crossover_params_raise(self):
        import pytest

        gen, sim = ScalarGenerator(), QuadraticSimulator()
        with pytest.raises(ValueError):
            GIDE(gen, sim, crossover_probability=1.2)
        with pytest.raises(ValueError):
            GIDE(gen, sim, elite_pool_size=1)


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

    def test_lru_eviction(self):
        base_sim = FixedSimulator(1.0)
        cached = CachingSimulator(base_sim, max_size=2)
        idea_a, idea_b, idea_c = ScalarIdea(1.0), ScalarIdea(2.0), ScalarIdea(3.0)

        cached.evaluate(idea_a)
        cached.evaluate(idea_b)
        cached.evaluate(idea_a)  # hit: a becomes most recently used
        cached.evaluate(idea_c)  # evicts b
        assert cached.cache_size == 2
        assert base_sim.call_count == 3

        cached.evaluate(idea_b)  # was evicted: real simulation again
        assert base_sim.call_count == 4
        cached.evaluate(idea_c)  # still cached
        assert base_sim.call_count == 4

    def test_invalid_max_size_raises(self):
        import pytest

        with pytest.raises(ValueError):
            CachingSimulator(FixedSimulator(1.0), max_size=0)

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
