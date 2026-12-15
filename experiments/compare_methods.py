"""Compare GIDE vs random search vs a genetic algorithm under one budget.

Every method receives the same budget of ``simulator.evaluate`` calls and
the same per-idea simulator streams (the simulator derives its RNG from
the idea, independently of call order).  GIDE honours the budget through
``max_evaluations``; if a method stops early its curve is padded with the
final value and the *actual* number of evaluations is reported.

Examples:
    python -m experiments.compare_methods
    python -m experiments.compare_methods --budget 300 --runs 5 --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import List, Tuple

import numpy as np

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gide import GIDE, CachingSimulator
from gide.utils import sort_ideas
from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.config import SIM_CONFIG

PENALTY = float(SIM_CONFIG["PENALTY"])


# ---------------------------------------------------------------------------
# Baseline optimisers (each returns a best-so-far fitness curve)
# ---------------------------------------------------------------------------

def random_search(generator, simulator, budget: int) -> List[float]:
    """Uniform random sampling for ``budget`` evaluations."""
    curve: List[float] = []
    best = float("inf")
    for _ in range(budget):
        best = min(best, float(simulator.evaluate(generator.generate_initial())))
        curve.append(best)
    return curve


def genetic_algorithm(generator, simulator, budget: int, rng: random.Random,
                      pop_size: int = 20, mutation_rate: float = 0.3) -> List[float]:
    """Tournament GA with uniform crossover, mutation, and elitism."""
    curve: List[float] = []
    best = float("inf")
    evaluations = 0

    population = []
    for _ in range(min(pop_size, budget)):
        idea = generator.generate_initial()
        kpi = float(simulator.evaluate(idea))
        evaluations += 1
        population.append((idea, kpi))
        best = min(best, kpi)
        curve.append(best)

    def tournament() -> object:
        candidates = rng.choices(population, k=3)
        return min(candidates, key=lambda item: item[1])[0]

    while evaluations < budget:
        population = sort_ideas(population, maximize=False)
        new_population = population[: pop_size // 2]  # elites

        while len(new_population) < pop_size and evaluations < budget:
            parent_a, parent_b = tournament(), tournament()
            if rng.random() < 0.6:
                child = generator.crossover(parent_a, parent_b)
            else:
                child = parent_a.clone()
            roll = rng.random()
            if roll < mutation_rate:
                child = generator.generate_random_mutation(child)
            elif roll < mutation_rate + 0.4:
                child = generator.generate_improvement(child)

            kpi = float(simulator.evaluate(child))
            evaluations += 1
            new_population.append((child, kpi))
            best = min(best, kpi)
            curve.append(best)

        population = new_population

    return curve[:budget]


def run_gide_method(generator, simulator, budget: int, seed: int) -> Tuple[List[float], int]:
    """Run GIDE with a hard evaluation budget; return (curve, evaluations used)."""
    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=8,
        max_deepening_depth=5,
        mutation_probability=0.2,
        num_children_per_step=5,
        maximize_kpi=False,
        verbose=False,
        max_evaluations=budget,
        max_restarts=1000,  # the budget, not the restart count, stops the search
        num_seeds_to_deepen=3,
        rng=random.Random(seed + 777),
    )
    gide.run()
    return gide.get_convergence_curve(), gide.evaluations_used


# ---------------------------------------------------------------------------
# Comparison driver
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare GIDE, random search, and GA.")
    parser.add_argument("--budget", type=int, default=500, help="evaluation calls per method per run")
    parser.add_argument("--runs", type=int, default=3, help="independent runs per method")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc-runs", type=int, default=200, help="Monte Carlo runs per evaluation")
    parser.add_argument("--pop-size", type=int, default=20)
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--output-json", default=os.path.join(here, "compare_results.json"))
    parser.add_argument("--output-plot", default=os.path.join(here, "convergence_comparison.png"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(argv)


def run_comparison(argv=None):
    args = parse_args(argv)
    budget, n_runs = args.budget, args.runs

    config = dict(SIM_CONFIG)
    config["NUM_MONTE_CARLO_RUNS"] = args.mc_runs

    print("=" * 64)
    print(" Optimiser comparison")
    print(f" Budget (evaluation calls): {budget} | Runs per method: {n_runs}")
    print("=" * 64)

    curves = {"GIDE": [], "Random Search": [], "Genetic Algorithm": []}
    diagnostics = {"GIDE": [], "Random Search": [], "Genetic Algorithm": []}

    def record(method, curve, used, cached_simulator):
        final = curve[-1] if curve else float("inf")
        padded = list(curve) + [final] * max(0, budget - len(curve))
        curves[method].append(padded[:budget])
        diagnostics[method].append({
            "final_fitness": final,
            "evaluations_used": used,
            "unique_simulations": cached_simulator.misses,
            "feasible": bool(final < PENALTY),
        })
        print(
            f"  {method:<20} final fitness = {final:.2f} | evaluations = {used} | "
            f"unique simulations = {cached_simulator.misses} | feasible = {final < PENALTY}"
        )

    for run_idx in range(n_runs):
        seed = args.seed + run_idx * 1009
        print(f"\n[Run {run_idx + 1}/{n_runs}] seed={seed}")

        # GIDE -------------------------------------------------------------
        gen = DroneIdeaGenerator(rng=random.Random(seed))
        cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
        curve, used = run_gide_method(gen, cached, budget, seed)
        record("GIDE", curve, used, cached)

        # Random search ------------------------------------------------------
        gen = DroneIdeaGenerator(rng=random.Random(seed))
        cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
        record("Random Search", random_search(gen, cached, budget), budget, cached)

        # Genetic algorithm ---------------------------------------------------
        gen = DroneIdeaGenerator(rng=random.Random(seed))
        cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
        ga_curve = genetic_algorithm(
            gen, cached, budget, rng=random.Random(seed), pop_size=args.pop_size,
        )
        record("Genetic Algorithm", ga_curve, budget, cached)

    summary = {}
    print("\n" + "=" * 64)
    print(" Summary (median / best final fitness over runs)")
    print("=" * 64)
    for method, runs_diag in diagnostics.items():
        finals = [d["final_fitness"] for d in runs_diag]
        summary[method] = {
            "runs": runs_diag,
            "median_final_fitness": float(np.median(finals)),
            "best_final_fitness": float(min(finals)),
            "feasible_rate": float(np.mean([d["feasible"] for d in runs_diag])),
        }
        print(
            f"  {method:<20} median = {summary[method]['median_final_fitness']:.2f} | "
            f"best = {summary[method]['best_final_fitness']:.2f} | "
            f"feasible {summary[method]['feasible_rate']:.0%}"
        )

    payload = {
        "budget_evaluations": budget,
        "runs_per_method": n_runs,
        "seed": args.seed,
        "mc_runs_per_evaluation": args.mc_runs,
        "methods": summary,
    }
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n[compare] Summary saved: {args.output_json}")

    if not args.no_plot:
        median_curves = {
            method: np.median(np.array(method_curves), axis=0)
            for method, method_curves in curves.items()
        }
        _plot_convergence(median_curves, budget, args.output_plot)

    return payload


def _plot_convergence(results: dict, budget: int, output: str) -> None:
    """Plot median best-fitness curves (symlog scale) and save the figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor(fig.get_facecolor())
        fig.patch.set_facecolor("#0d1117")

        colors = {"GIDE": "#44ff88", "Random Search": "#ff6644", "Genetic Algorithm": "#4488ff"}
        styles = {"GIDE": "-", "Random Search": "--", "Genetic Algorithm": "-."}
        widths = {"GIDE": 2.5, "Random Search": 1.8, "Genetic Algorithm": 1.8}

        x = np.arange(1, budget + 1)
        for method, curve in results.items():
            ax.plot(x, curve, label=method, color=colors[method],
                    linestyle=styles[method], linewidth=widths[method], alpha=0.9)

        ax.axhline(y=PENALTY, color="#ff4444", alpha=0.3, linestyle=":",
                   label="Feasibility penalty boundary")
        ax.set_xlabel("Evaluation calls", color="#aaaaaa", fontsize=11)
        ax.set_ylabel("Best fitness (median over runs, symlog)", color="#aaaaaa", fontsize=11)
        ax.set_title("Convergence of optimisers on drone-swarm tactics", color="white", fontsize=13, pad=12)
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444444", labelcolor="white", fontsize=10)
        ax.set_xlim(1, budget)
        ax.set_yscale("symlog", linthresh=10)
        ax.grid(alpha=0.15, color="#ffffff")

        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[compare] Plot saved: {output}")
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[compare] Plot unavailable: {exc}")


if __name__ == "__main__":
    run_comparison()
