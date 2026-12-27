"""Smoke/integration tests for experiment scripts and statistics helpers."""

import json
import os

import pytest

from drone_problem import DroneSimulator
from drone_problem.idea import DroneIdea
from drone_problem.visualize import animate_trajectory, plot_static_trajectories


def make_idea():
    return DroneIdea({
        "num_scout_drones": 1,
        "scout_formation": "wedge",
        "attack_drones": 3,
        "attack_pattern": "frontal",
        "altitude": 45.0,
        "approach_speed": 25.0,
        "evasion_maneuver": "barrel",
        "use_decoy": True,
    })


# ---------------------------------------------------------------------------
# Statistics helpers (compare_methods)
# ---------------------------------------------------------------------------

class TestCompareStatistics:
    def test_mann_whitney_separated_samples(self):
        from experiments.compare_methods import mann_whitney_u

        u_stat, p_value = mann_whitney_u([1, 2, 3, 4], [10, 11, 12, 13])
        assert u_stat == 0.0
        assert p_value < 0.05

    def test_mann_whitney_identical_samples(self):
        from experiments.compare_methods import mann_whitney_u

        _, p_value = mann_whitney_u([5, 5, 5], [5, 5, 5])
        assert p_value == 1.0

    def test_bootstrap_median_ci_brackets_median(self):
        from experiments.compare_methods import bootstrap_median_ci

        low, median, high = bootstrap_median_ci([3, 5, 5, 6, 9, 20], seed=0)
        assert low <= median <= high
        assert median == 5.5


# ---------------------------------------------------------------------------
# Experiment scripts (smoke runs with tiny budgets)
# ---------------------------------------------------------------------------

class TestExperimentScripts:
    def test_compare_methods_smoke(self, tmp_path):
        from experiments.compare_methods import run_comparison

        out_json = str(tmp_path / "compare.json")
        payload = run_comparison([
            "--budget", "30", "--runs", "1", "--mc-runs", "10",
            "--seed", "5",
            "--output-json", out_json,
            "--output-plot", str(tmp_path / "compare.png"),
        ])
        assert os.path.exists(str(tmp_path / "compare.png"))
        assert os.path.exists(out_json)
        for method in ("GIDE", "Random Search", "Genetic Algorithm"):
            diag = payload["methods"][method]["runs"][0]
            assert diag["evaluations_used"] <= 30
            assert "median_ci95" in payload["methods"][method]
        assert "Random Search" in payload["comparisons_vs_gide"]

    def test_ablation_smoke(self, tmp_path):
        from experiments.ablation import run_ablation

        out_json = str(tmp_path / "ablation.json")
        payload = run_ablation([
            "--budget", "25", "--mc-runs", "10", "--seeds", "42",
            "--factors", "mutation_probability",
            "--output", out_json,
        ])
        assert os.path.exists(str(tmp_path / "ablation_plot.png"))
        assert os.path.exists(out_json)
        levels = payload["factors"]["mutation_probability"]
        assert set(levels) == {"0.0", "0.1", "0.2", "0.4"}
        assert levels["0.2"]["runs"][0]["evaluations_used"] <= 25

    def test_robustness_smoke_and_pareto(self, tmp_path):
        from experiments.robustness import pareto_front, run_robustness

        rows = [
            {"total_drones": 3, "prob_x": 0.5},
            {"total_drones": 4, "prob_x": 0.9},
            {"total_drones": 5, "prob_x": 0.8},   # dominated by the 4-drone row
            {"total_drones": 6, "prob_x": 0.99},
        ]
        front = pareto_front(rows, "prob_x")
        assert [r["total_drones"] for r in front] == [3, 4, 6]

        out_json = str(tmp_path / "robustness.json")
        payload = run_robustness([
            "--validation-runs", "20", "--scenarios", "base",
            "--output", out_json,
        ])
        assert os.path.exists(str(tmp_path / "robustness_pareto.png"))
        assert os.path.exists(out_json)
        assert payload["results"]
        assert payload["pareto_robust"]

    def test_run_gide_main_smoke(self, tmp_path):
        from experiments.run_gide import main as run_gide_main

        out_json = str(tmp_path / "gide_result.json")
        best = run_gide_main([
            "--seed", "3", "--initial-ideas", "3", "--seeds-to-deepen", "1",
            "--depth", "2", "--restarts", "1", "--mc-runs", "5",
            "--validation-runs", "20", "--output", out_json,
            "--no-plot", "--quiet",
        ])
        assert best is not None
        payload = json.loads(open(out_json, encoding="utf-8").read())
        assert payload["algorithm"] == "GIDE"
        assert payload["validation"]["runs"] == 20
        assert payload["total_drones"] == best.total_drones

    def test_plot_results_from_json(self, tmp_path):
        from experiments.plot_results import main as plot_main

        result_path = tmp_path / "result.json"
        result_path.write_text(
            json.dumps({"convergence_curve": [1005.0, 12.0, 6.0], "fitness": 6.0}),
            encoding="utf-8",
        )
        out_png = str(tmp_path / "curve.png")
        plot_main([str(result_path), "--output", out_png])
        assert os.path.exists(out_png)


# ---------------------------------------------------------------------------
# Scenario suite (statistics helpers + smoke runs)
# ---------------------------------------------------------------------------

class TestScenarioSuite:
    def test_wilcoxon_perfect_and_null(self):
        from experiments.scenario_suite import wilcoxon_signed_rank, win_tie_loss

        # n=5, all differences one-sided: W=0, normal approximation p~0.059
        # (the exact two-sided p would be 0.0625; the approximation is close).
        w_stat, p_value = wilcoxon_signed_rank([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
        assert w_stat == 0.0
        assert 0.04 < p_value < 0.07

        # n=10, all one-sided: clearly significant.
        _, p_strong = wilcoxon_signed_rank(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        )
        assert p_strong < 0.01

        _, p_null = wilcoxon_signed_rank([5, 5, 5], [5, 5, 5])
        assert p_null == 1.0

        assert win_tie_loss([1, 5, 9], [2, 5, 3]) == {"wins": 1, "ties": 1, "losses": 1}

    def test_suite_smoke_two_scenarios(self, tmp_path):
        from experiments.scenario_suite import run_suite

        out_json = str(tmp_path / "suite.json")
        payload = run_suite([
            "--scenarios", "base,strong_ad", "--budgets", "30",
            "--runs", "2", "--mc-runs", "10",
            "--validation-runs", "30",
            "--output", out_json, "--workers", "1",
        ])
        assert os.path.exists(out_json)
        assert set(payload["scenarios"]) == {"base", "strong_ad"}
        block = payload["scenarios"]["base"]["budgets"]["30"]
        for method in ("GIDE", "Genetic Algorithm", "Random Search"):
            assert "median_curves" in block
            assert block["methods"][method]["final_fitnesses"]
        assert "Genetic Algorithm" in block["comparisons_vs_gide"]
        assert payload["cross_scenario_transfer"]["strong_ad"]["30"]["GIDE"]["worst_case_prob"] >= 0.0


# ---------------------------------------------------------------------------
# Visualisation animation and console entry points
# ---------------------------------------------------------------------------

class TestVisualizeAndEntryPoints:
    def test_static_trajectory_plot_written(self, tmp_path):
        png_path = str(tmp_path / "trajectory.png")
        plot_static_trajectories(
            make_idea(), DroneSimulator(seed=2), save_path=png_path, show=False,
        )
        assert os.path.exists(png_path)
        assert os.path.getsize(png_path) > 0

    def test_animate_trajectory_writes_gif(self, tmp_path):
        gif_path = str(tmp_path / "trajectory.gif")
        animate_trajectory(make_idea(), DroneSimulator(seed=2), save_gif=gif_path, show=False)
        assert os.path.exists(gif_path)
        assert os.path.getsize(gif_path) > 0

    def test_console_entry_points_registered(self):
        from importlib.metadata import entry_points

        try:
            scripts = entry_points(group="console_scripts")
        except TypeError:  # older importlib.metadata API
            scripts = entry_points().get("console_scripts", [])
        names = {entry.name for entry in scripts}
        if not {"gide-run", "gide-compare"} <= names:
            pytest.skip("package console scripts not installed in this environment")
