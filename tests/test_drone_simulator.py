"""Unit tests for the drone-swarm simulator and generator."""

import json
import random

import numpy as np
import pytest

from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.config import SIM_CONFIG
from drone_problem.idea import DroneIdea
from gide import CachingSimulator


def make_idea(**overrides) -> DroneIdea:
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


def make_simulator(seed=42, runs=None, **cfg_overrides):
    cfg = dict(SIM_CONFIG)
    if runs is not None:
        cfg["NUM_MONTE_CARLO_RUNS"] = runs
    cfg.update(cfg_overrides)
    return DroneSimulator(config=cfg, seed=seed)


@pytest.fixture
def simulator():
    return DroneSimulator(seed=42)


@pytest.fixture
def generator():
    return DroneIdeaGenerator(rng=random.Random(0))


# ---------------------------------------------------------------------------
# Fitness encoding
# ---------------------------------------------------------------------------

class TestFitnessEncoding:
    def test_feasible_fitness_equals_cost_minus_margin(self):
        fitness = DroneSimulator.fitness_from_probability(1.0, 6)
        assert fitness < 6.0  # margin bonus, but still ~cost
        assert fitness > 5.0

    def test_margin_breaks_ties_at_equal_cost(self):
        assert DroneSimulator.fitness_from_probability(0.99, 5) < (
            DroneSimulator.fitness_from_probability(0.975, 5)
        )

    def test_cost_dominates_margin_among_feasible(self):
        assert DroneSimulator.fitness_from_probability(0.97, 4) < (
            DroneSimulator.fitness_from_probability(0.99, 5)
        )

    def test_deficit_dominates_cost_among_infeasible(self):
        assert DroneSimulator.fitness_from_probability(0.94, 12) < (
            DroneSimulator.fitness_from_probability(0.50, 3)
        )

    def test_every_feasible_beats_every_infeasible(self):
        # Ranking threshold is SUCCESS_THRESHOLD + FITNESS_SAFETY_MARGIN (0.97).
        worst_feasible = DroneSimulator.fitness_from_probability(0.97, 12)
        best_infeasible = DroneSimulator.fitness_from_probability(0.969, 3)
        assert worst_feasible < best_infeasible


# ---------------------------------------------------------------------------
# Simulator behaviour
# ---------------------------------------------------------------------------

class TestDroneSimulator:
    def test_evaluate_returns_float(self, simulator):
        assert isinstance(simulator.evaluate(make_idea()), float)

    def test_detailed_result_is_consistent(self, simulator):
        idea = make_idea()
        result = simulator.evaluate_detailed(idea)
        assert 0.0 <= result.metrics["hit_probability"] <= 1.0
        assert result.feasible == (result.metrics["hit_probability"] >= SIM_CONFIG["SUCCESS_THRESHOLD"])
        expected = DroneSimulator.fitness_from_probability(
            result.metrics["hit_probability"], idea.total_drones
        )
        assert result.fitness == pytest.approx(expected)

    def test_weak_tactic_is_infeasible(self, simulator):
        idea = make_idea(
            num_scout_drones=1, attack_drones=2, altitude=90.0,
            approach_speed=10.0, evasion_maneuver="none", use_decoy=False,
        )
        result = simulator.evaluate_detailed(idea)
        assert result.feasible is False
        assert result.fitness >= SIM_CONFIG["PENALTY"]

    def test_strong_swarm_is_feasible(self, simulator):
        idea = make_idea(
            num_scout_drones=4, attack_drones=8, altitude=40.0,
            approach_speed=20.0, evasion_maneuver="barrel", use_decoy=True,
        )
        result = simulator.evaluate_detailed(idea)
        assert result.feasible is True
        assert result.fitness < SIM_CONFIG["PENALTY"]

    def test_hit_probability_range(self, simulator):
        prob = simulator.compute_hit_probability(make_idea())
        assert 0.0 <= prob <= 1.0

    def test_scouts_alone_cannot_hit(self, simulator):
        idea = make_idea(num_scout_drones=5, attack_drones=0)
        assert simulator.compute_hit_probability(idea) == 0.0
        assert simulator.evaluate_detailed(idea).feasible is False

    def test_decoy_improves_hit_probability(self):
        sim = make_simulator(seed=7, runs=400)
        common = dict(
            num_scout_drones=1, attack_drones=5, altitude=60.0,
            approach_speed=15.0, evasion_maneuver="zigzag", attack_pattern="frontal",
        )
        without = sim.compute_hit_probability(make_idea(use_decoy=False, **common))
        with_decoy = sim.compute_hit_probability(make_idea(use_decoy=True, **common))
        assert with_decoy > without + 0.05

    def test_altitude_inside_one_band_is_equivalent(self, simulator):
        # Same band, everything else equal: identical effective signature,
        # hence identical (order-independent) estimates.
        low_a = simulator.evaluate(make_idea(altitude=35.0))
        low_b = simulator.evaluate(make_idea(altitude=45.0))
        assert low_a == low_b
        assert simulator.effective_signature(make_idea(altitude=35.0)) == (
            simulator.effective_signature(make_idea(altitude=45.0))
        )

    def test_results_do_not_depend_on_evaluation_order(self):
        idea_a = make_idea(attack_pattern="frontal", attack_drones=4)
        idea_b = make_idea(attack_pattern="swarm", attack_drones=6, altitude=80.0)
        sim_ab = make_simulator(seed=123)
        ab = (sim_ab.evaluate(idea_a), sim_ab.evaluate(idea_b))
        sim_ba = make_simulator(seed=123)
        ba = (sim_ba.evaluate(idea_a), sim_ba.evaluate(idea_b))
        assert ab == ba

    def test_terminal_accuracy_drops_at_high_speed(self, simulator):
        slow = simulator._terminal_hit_probability(make_idea(altitude=60.0, approach_speed=22.0))
        fast = simulator._terminal_hit_probability(make_idea(altitude=60.0, approach_speed=30.0))
        assert slow == 1.0
        assert fast < slow

    def test_low_altitude_terminal_tradeoff(self, simulator):
        low = simulator._terminal_hit_probability(make_idea(altitude=35.0, approach_speed=20.0))
        mid = simulator._terminal_hit_probability(make_idea(altitude=60.0, approach_speed=20.0))
        # Low altitude: harder to intercept (checked elsewhere) but worse
        # terminal accuracy; mid altitude keeps full terminal accuracy.
        assert low == pytest.approx(0.9)
        assert mid == 1.0

    def test_empty_interceptor_stock_disarms_defence(self):
        weak = make_idea(
            num_scout_drones=1, attack_drones=2, altitude=90.0,
            approach_speed=15.0, evasion_maneuver="none", use_decoy=False,
            attack_pattern="frontal",
        )
        armed = make_simulator(seed=3, runs=200)
        disarmed = make_simulator(seed=3, runs=200, INTERCEPTOR_STOCK=0)
        assert disarmed.compute_hit_probability(weak) > (
            armed.compute_hit_probability(weak) + 0.5
        )

    def test_moving_target_path_actually_moves(self):
        idea = make_idea(attack_pattern="frontal", attack_drones=4, num_scout_drones=1)
        sim = make_simulator(seed=1)
        _, _, target_path = sim.simulate_trajectory_with_target(idea)
        assert len(target_path) > 2
        assert max(float(np.linalg.norm(p)) for p in target_path) > 1e-6

        still_sim = make_simulator(seed=1, WIND_MAX_SPEED=0.0, TARGET_SPEED_MAX=0.0)
        _, _, still_path = still_sim.simulate_trajectory_with_target(idea)
        assert max(float(np.linalg.norm(p)) for p in still_path) == 0.0

    def test_trajectory_structure(self, simulator):
        idea = make_idea(attack_drones=3, num_scout_drones=1)
        trajectories, survived = simulator.simulate_trajectory(idea)
        assert len(trajectories) == idea.total_drones
        assert len(survived) == idea.total_drones
        for traj in trajectories:
            assert traj  # at least the start point is recorded
            assert isinstance(traj[0], np.ndarray)
            assert traj[0].shape == (2,)

    def test_altitude_band_classification(self, simulator):
        assert simulator._get_altitude_band(35.0) == "low"
        assert simulator._get_altitude_band(60.0) == "mid"
        assert simulator._get_altitude_band(85.0) == "high"

    def test_intercept_probability_ordering(self, simulator):
        by_evasion = [
            simulator._base_intercept_prob(make_idea(altitude=60.0, evasion_maneuver=m))
            for m in ("none", "zigzag", "barrel")
        ]
        assert by_evasion[0] > by_evasion[1] > by_evasion[2]

        by_altitude = [
            simulator._base_intercept_prob(make_idea(altitude=a, evasion_maneuver="none"))
            for a in (35.0, 60.0, 85.0)
        ]
        assert by_altitude[0] < by_altitude[1] < by_altitude[2]


# ---------------------------------------------------------------------------
# Formation / pattern layout (every parameter must have a causal effect)
# ---------------------------------------------------------------------------

class TestStartLayout:
    def test_swarm_waves_are_more_staggered_than_frontal(self, simulator):
        frontal = make_idea(attack_pattern="frontal", attack_drones=8, num_scout_drones=1)
        swarm = make_idea(attack_pattern="swarm", attack_drones=8, num_scout_drones=1)
        _, _, radii_frontal, _, _ = simulator._start_layout(frontal, np.random.default_rng(0))
        _, _, radii_swarm, _, _ = simulator._start_layout(swarm, np.random.default_rng(0))
        attacker_radii_frontal = radii_frontal[1:]
        attacker_radii_swarm = radii_swarm[1:]
        assert attacker_radii_frontal.max() - attacker_radii_frontal.min() <= 5.0
        assert attacker_radii_swarm.max() - attacker_radii_swarm.min() > 20.0

    def test_wedge_scouts_trail_in_order(self, simulator):
        wedge = make_idea(
            scout_formation="wedge", num_scout_drones=4, attack_drones=2,
        )
        _, _, radii, is_attacker, _ = simulator._start_layout(wedge, np.random.default_rng(0))
        scout_radii = radii[~is_attacker]
        assert np.all(np.diff(scout_radii) > 0)
        assert scout_radii.max() - scout_radii.min() > 20.0

    def test_line_scouts_arrive_together(self, simulator):
        line = make_idea(
            scout_formation="line", num_scout_drones=4, attack_drones=2,
        )
        _, _, radii, is_attacker, _ = simulator._start_layout(line, np.random.default_rng(0))
        scout_radii = radii[~is_attacker]
        assert scout_radii.max() - scout_radii.min() <= 5.0

    def test_frontal_concentrates_in_one_sector_pincer_uses_two(self, simulator):
        frontal = make_idea(attack_pattern="frontal", attack_drones=6, num_scout_drones=1)
        pincer = make_idea(attack_pattern="pincer", attack_drones=6, num_scout_drones=1)
        _, _, _, is_atk_f, angles_f = simulator._start_layout(frontal, np.random.default_rng(0))
        _, _, _, is_atk_p, angles_p = simulator._start_layout(pincer, np.random.default_rng(0))
        sectors_f = {DroneSimulator._sector_for_angle(float(a)) for a in angles_f[is_atk_f]}
        sectors_p = {DroneSimulator._sector_for_angle(float(a)) for a in angles_p[is_atk_p]}
        assert len(sectors_f) == 1
        assert len(sectors_p) == 2


# ---------------------------------------------------------------------------
# Caching with effective signatures
# ---------------------------------------------------------------------------

class TestCachingWithSimulator:
    def test_equivalent_altitudes_share_one_cache_entry(self):
        cached = CachingSimulator(make_simulator(seed=5))
        first = cached.evaluate(make_idea(altitude=35.0))
        second = cached.evaluate(make_idea(altitude=45.0))
        assert first == second
        assert cached.cache_size == 1
        assert cached.misses == 1
        assert cached.hits == 1


# ---------------------------------------------------------------------------
# Idea and generator
# ---------------------------------------------------------------------------

class TestIdeaAndGenerator:
    def test_counts(self):
        idea = make_idea(num_scout_drones=3, attack_drones=5)
        assert idea.total_drones == 8
        assert idea.attacker_count == 5
        assert idea.scout_count == 3
        assert "DroneIdea(" in repr(idea)

    def test_clone_independence(self):
        idea = make_idea(altitude=50.0)
        clone = idea.clone()
        clone.params["altitude"] = 99.9
        assert idea.params["altitude"] == 50.0

    def test_to_dict_is_serializable(self):
        assert isinstance(json.dumps(make_idea().to_dict()), str)

    def test_generator_respects_ranges(self, generator):
        from drone_problem.config import PARAM_RANGES

        for _ in range(10):
            idea = generator.generate_initial()
            for name, spec in PARAM_RANGES.items():
                value = idea.params[name]
                if isinstance(spec, list):
                    assert value in spec
                else:
                    lo, hi = spec
                    assert lo <= value <= hi

    def test_improvement_always_changes_something(self, generator):
        at_lo = make_idea(
            num_scout_drones=1, scout_formation="line", attack_drones=2,
            attack_pattern="frontal", altitude=30.0, approach_speed=10.0,
            evasion_maneuver="none", use_decoy=False,
        )
        at_hi = make_idea(
            num_scout_drones=4, scout_formation="random", attack_drones=8,
            attack_pattern="swarm", altitude=100.0, approach_speed=30.0,
            evasion_maneuver="barrel", use_decoy=True,
        )
        for parent in (at_lo, at_hi):
            for _ in range(20):
                child = generator.generate_improvement(parent)
                diffs = sum(1 for k in parent.params if parent.params[k] != child.params[k])
                assert 1 <= diffs <= 2

    def test_structured_improvements_cover_parameters_and_directions(self):
        parent = make_idea(altitude=60.0, approach_speed=20.0, attack_drones=5)
        gen = DroneIdeaGenerator(rng=random.Random(0))
        first = gen.structured_improvements(parent, 8)
        second = gen.structured_improvements(parent, 8)
        assert len(first) == len(second) == 8
        # Each single-parameter neighbour differs in exactly one parameter.
        for child in first + second:
            diffs = [k for k in parent.params if parent.params[k] != child.params[k]]
            assert len(diffs) == 1
        # Consecutive calls alternate the direction for the same coordinates.
        children_1 = {k: v for child in first for k, v in child.params.items() if parent.params[k] != v}
        children_2 = {k: v for child in second for k, v in child.params.items() if parent.params[k] != v}
        assert set(children_1) == set(parent.params)
        assert all(children_1[k] != children_2[k] for k in ("altitude", "approach_speed"))

    def test_structured_improvements_respect_boundaries(self):
        at_hi = make_idea(
            num_scout_drones=4, scout_formation="random", attack_drones=8,
            attack_pattern="swarm", altitude=100.0, approach_speed=30.0,
            evasion_maneuver="barrel", use_decoy=True,
        )
        at_lo = make_idea(
            num_scout_drones=1, scout_formation="line", attack_drones=2,
            attack_pattern="frontal", altitude=30.0, approach_speed=10.0,
            evasion_maneuver="none", use_decoy=False,
        )
        from drone_problem.config import PARAM_RANGES

        gen = DroneIdeaGenerator(rng=random.Random(0))
        for parent in (at_lo, at_hi):
            for child in gen.structured_improvements(parent, 8):
                for name, spec in PARAM_RANGES.items():
                    value = child.params[name]
                    if isinstance(spec, list):
                        assert value in spec
                    else:
                        lo, hi = spec
                        assert lo <= value <= hi

    def test_generator_is_reproducible_with_seeded_rng(self):
        gen_a = DroneIdeaGenerator(rng=random.Random(3))
        gen_b = DroneIdeaGenerator(rng=random.Random(3))
        seq_a = [gen_a.generate_initial().to_dict() for _ in range(5)]
        seq_b = [gen_b.generate_initial().to_dict() for _ in range(5)]
        assert seq_a == seq_b

    def test_crossover_takes_values_from_parents(self, generator):
        parent_a = make_idea(altitude=35.0, attack_drones=3, evasion_maneuver="none")
        parent_b = make_idea(altitude=85.0, attack_drones=7, evasion_maneuver="barrel")
        for _ in range(10):
            child = generator.crossover(parent_a, parent_b)
            for key in parent_a.params:
                assert child.params[key] in {parent_a.params[key], parent_b.params[key]}
