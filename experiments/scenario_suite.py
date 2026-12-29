"""Multi-scenario benchmark suite: optimisers across air-defence regimes.

The suite runs GIDE, a genetic algorithm, and random search over a
scenario portfolio that spans easy (weak defence), baseline, and hard
regimes (stronger interceptors, more channels, larger stock, long range,
heavy wind/moving target, jammed radar, and a combined nightmare case).
Stressing the hard regimes is deliberate: when the feasible region is
wide, all optimisers look equal; difficulty separates them.

Reported per scenario and method: final fitness over repeated runs,
feasible rate, best-fitness curve summaries (area under the curve and
evaluations-to-first-feasible), paired Mann-Whitney and Wilcoxon
comparisons against GIDE sharing seeds, and win/tie/loss counts.  The
suite also reports the best tactic found per scenario and its validated
hit probability across *all* scenarios (cross-scenario transfer).

Examples:
    python -m experiments.scenario_suite
    python -m experiments.scenario_suite --budgets 100 300 --runs 3 --mc-runs 50
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from collections.abc import Sequence
from typing import cast

import numpy as np

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.config import SIM_CONFIG
from drone_problem.idea import DroneIdea
from experiments.compare_methods import bootstrap_median_ci, mann_whitney_u
from gide import GIDE, CachingSimulator
from gide.utils import sort_ideas

PENALTY = float(SIM_CONFIG["PENALTY"])

SCENARIOS: dict[str, dict] = {
    "base": {},
    "weak_ad": {"BASE_INTERCEPT_PROB": 0.08, "INTERCEPTOR_STOCK": 50},
    "strong_ad": {"BASE_INTERCEPT_PROB": 0.16, "AD_CHANNELS_PER_SECTOR": 3, "INTERCEPTOR_STOCK": 160},
    "very_strong_ad": {"BASE_INTERCEPT_PROB": 0.20, "AD_CHANNELS_PER_SECTOR": 4, "INTERCEPTOR_STOCK": 320},
    "long_range": {"START_RADIUS": 260.0, "DETECTION_RADIUS": 100.0},
    "short_range": {"START_RADIUS": 140.0, "DETECTION_RADIUS": 90.0},
    "high_wind": {"WIND_MAX_SPEED": 8.0, "TARGET_SPEED_MAX": 3.0},
    "heavy_jamming": {"SCOUT_JAM_PER_SCOUT": 0.70, "SCOUT_JAM_MIN_FACTOR": 0.25},
    "low_stock": {"INTERCEPTOR_STOCK": 25},
    "nightmare": {
        "BASE_INTERCEPT_PROB": 0.18,
        "AD_CHANNELS_PER_SECTOR": 3,
        "INTERCEPTOR_STOCK": 200,
        "WIND_MAX_SPEED": 6.0,
        "TARGET_SPEED_MAX": 3.0,
        "START_RADIUS": 240.0,
    },
}

# Expected qualitative difficulty (documentation only).
SCENARIO_DIFFICULTY: dict[str, str] = {
    "weak_ad": "easy",
    "base": "baseline",
    "high_wind": "environmental",
    "heavy_jamming": "environmental (favourable)",
    "low_stock": "logistics",
    "long_range": "geometric",
    "short_range": "geometric (hard)",
    "strong_ad": "hard",
    "very_strong_ad": "very hard",
    "nightmare": "combined hard",
}


# ---------------------------------------------------------------------------
# Optimisers under test (local copies; GIDE is imported from the core)
# ---------------------------------------------------------------------------

def random_search(generator, simulator, budget: int) -> list[float]:
    curve: list[float] = []
    best = float("inf")
    for _ in range(budget):
        best = min(best, float(simulator.evaluate(generator.generate_initial())))
        curve.append(best)
    return curve


def genetic_algorithm(generator, simulator, budget: int, rng: random.Random,
                      pop_size: int = 20, mutation_rate: float = 0.3) -> tuple[list[float], DroneIdea]:
    curve: list[float] = []
    best = float("inf")
    best_idea: DroneIdea | None = None
    evaluations = 0

    population: list[tuple[DroneIdea, float]] = []
    for _ in range(min(pop_size, budget)):
        idea = generator.generate_initial()
        kpi = float(simulator.evaluate(idea))
        evaluations += 1
        population.append((idea, kpi))
        if kpi < best:
            best, best_idea = kpi, idea
        curve.append(best)

    def tournament() -> DroneIdea:
        candidates = rng.choices(population, k=3)
        return min(candidates, key=lambda item: item[1])[0]

    while evaluations < budget:
        population = sort_ideas(population, maximize=False)
        new_population = population[: pop_size // 2]
        while len(new_population) < pop_size and evaluations < budget:
            parent_a, parent_b = tournament(), tournament()
            child = generator.crossover(parent_a, parent_b) if rng.random() < 0.6 else parent_a.clone()
            roll = rng.random()
            if roll < mutation_rate:
                child = generator.generate_random_mutation(child)
            elif roll < mutation_rate + 0.4:
                child = generator.generate_improvement(child)
            kpi = float(simulator.evaluate(child))
            evaluations += 1
            new_population.append((child, kpi))
            if kpi < best:
                best, best_idea = kpi, child
            curve.append(best)
        population = new_population

    assert best_idea is not None
    return curve[:budget], best_idea


def run_gide_method(
    generator, simulator, budget: int, seed: int, n_workers: int,
    crossover_probability: float = 0.4, ils_crossover_probability: float = 0.5,
    elite_pool_size: int = 6, crossover_polish_steps: int = 1,
    elite_diversity_size: int = 4, restart_from_elite_probability: float = 0.7,
    structured_step_probability: float = 1.0,
    children_per_step: int = 5, max_deepening_depth: int = 5, num_seeds_to_deepen: int = 3,
    multi_parent_depth: int = 1,
) -> tuple[list[float], DroneIdea]:
    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=8,
        mutation_probability=0.2,
        num_children_per_step=children_per_step,
        max_deepening_depth=max_deepening_depth,
        maximize_kpi=False,
        verbose=False,
        max_evaluations=budget,
        max_restarts=1000,
        num_seeds_to_deepen=num_seeds_to_deepen,
        rng=random.Random(seed + 777),
        n_workers=n_workers,
        crossover_probability=crossover_probability,
        ils_crossover_probability=ils_crossover_probability,
        elite_pool_size=elite_pool_size,
        crossover_polish_steps=crossover_polish_steps,
        elite_diversity_size=elite_diversity_size,
        restart_from_elite_probability=restart_from_elite_probability,
        structured_step_probability=structured_step_probability,
        multi_parent_depth=multi_parent_depth,
    )
    best_idea = cast(DroneIdea, gide.run())
    curve = gide.get_convergence_curve()
    final = curve[-1] if curve else float("inf")
    curve += [final] * max(0, budget - len(curve))
    return curve[:budget], best_idea


# ---------------------------------------------------------------------------
# Curve / paired-statistics helpers
# ---------------------------------------------------------------------------

def curve_metrics(curve: Sequence[float], budget: int) -> dict[str, object]:
    """Area under the symlog curve and evaluations to first feasible point."""
    values = [float(v) for v in curve]
    if not values:
        return {"auc_symlog": None, "evals_to_feasible": None}
    symlog = [math.copysign(math.log1p(abs(v)), v) for v in values]
    auc = float(sum(symlog) / max(1, len(symlog)))
    to_feasible = next((i + 1 for i, v in enumerate(values) if v < PENALTY), None)
    return {"auc_symlog": auc, "evals_to_feasible": to_feasible}


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Wilcoxon signed-rank test for paired samples (normal approximation).

    Differences ``a - b``; returns ``(W, p)`` with ``W`` the smaller of
    the positive/negative rank sums.  Zero differences are dropped.
    """
    diffs = [float(x) - float(y) for x, y in zip(a, b, strict=True) if float(x) != float(y)]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    pos = sum(r for r, d in zip(ranks, diffs, strict=True) if d > 0)
    neg = sum(r for r, d in zip(ranks, diffs, strict=True) if d < 0)
    w = min(pos, neg)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w <= 0:
        return float(w), 1.0
    z = max(0.0, abs(w - mean_w) - 0.5) / math.sqrt(var_w)
    p = math.erfc(z / math.sqrt(2.0))
    return float(w), float(min(1.0, p))


def win_tie_loss(gide_finals: Sequence[float], other_finals: Sequence[float]) -> dict[str, int]:
    """Paired wins/ties/losses of GIDE vs another method (lower is better)."""
    wins = ties = losses = 0
    for g, o in zip(gide_finals, other_finals, strict=True):
        if g < o - 1e-12:
            wins += 1
        elif o < g - 1e-12:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

def scenario_config(overrides: dict, mc_runs: int) -> dict:
    config = dict(SIM_CONFIG)
    config.update(overrides)
    config["NUM_MONTE_CARLO_RUNS"] = mc_runs
    return config


def run_scenario(name: str, budgets: Sequence[int], runs: int, seed_base: int,
                 mc_runs: int, n_workers: int, include_legacy: bool = True,
                 crossover_probability: float = 0.4,
                 ils_crossover_probability: float = 0.5,
                 elite_pool_size: int = 6,
                 crossover_polish_steps: int = 1,
                 elite_diversity_size: int = 4,
                 restart_from_elite_probability: float = 0.7,
                 structured_step_probability: float = 1.0,
                 children_per_step: int = 5,
                 max_deepening_depth: int = 5,
                 num_seeds_to_deepen: int = 3,
                 multi_parent_depth: int = 1) -> dict:
    print(f"\n### Scenario: {name} ({SCENARIO_DIFFICULTY.get(name, 'custom')}) overrides={SCENARIOS[name]}")
    scenario_result: dict[str, object] = {
        "overrides": SCENARIOS[name],
        "difficulty": SCENARIO_DIFFICULTY.get(name, "custom"),
        "budgets": {},
    }

    for budget in budgets:
        print(f"  Budget {budget}:")
        method_data: dict[str, dict] = {}
        best_tactics: dict[str, dict] = {}

        for run_idx in range(runs):
            seed = seed_base + run_idx * 1009
            config = scenario_config(SCENARIOS[name], mc_runs)

            # --- GIDE ---
            gen = DroneIdeaGenerator(rng=random.Random(seed))
            cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
            curve, idea = run_gide_method(
                gen, cached, budget, seed, n_workers,
                crossover_probability=crossover_probability,
                ils_crossover_probability=ils_crossover_probability,
                elite_pool_size=elite_pool_size,
                crossover_polish_steps=crossover_polish_steps,
                elite_diversity_size=elite_diversity_size,
                restart_from_elite_probability=restart_from_elite_probability,
                structured_step_probability=structured_step_probability,
                children_per_step=children_per_step,
                max_deepening_depth=max_deepening_depth,
                num_seeds_to_deepen=num_seeds_to_deepen,
                multi_parent_depth=multi_parent_depth,
            )
            method_data.setdefault("GIDE", {"curves": [], "finals": [], "aucs": [], "ttf": []})
            method_data["GIDE"]["curves"].append(curve)
            method_data["GIDE"]["finals"].append(float(curve[-1]) if curve else float("inf"))
            metrics = curve_metrics(curve, budget)
            method_data["GIDE"]["aucs"].append(metrics["auc_symlog"])
            method_data["GIDE"]["ttf"].append(metrics["evals_to_feasible"])
            prev = best_tactics.get("GIDE")
            if prev is None or float(curve[-1]) < prev["fitness"]:
                best_tactics["GIDE"] = {"idea": idea, "fitness": float(curve[-1])}

            # --- GIDE-Legacy (mutation-only: crossover disabled) ---
            if include_legacy:
                gen = DroneIdeaGenerator(rng=random.Random(seed))
                cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
                curve, idea = run_gide_method(
                    gen, cached, budget, seed, n_workers,
                    crossover_probability=0.0, ils_crossover_probability=0.0,
                )
                method_data.setdefault("GIDE-Legacy", {"curves": [], "finals": [], "aucs": [], "ttf": []})
                method_data["GIDE-Legacy"]["curves"].append(curve)
                method_data["GIDE-Legacy"]["finals"].append(float(curve[-1]) if curve else float("inf"))
                metrics = curve_metrics(curve, budget)
                method_data["GIDE-Legacy"]["aucs"].append(metrics["auc_symlog"])
                method_data["GIDE-Legacy"]["ttf"].append(metrics["evals_to_feasible"])
                prev = best_tactics.get("GIDE-Legacy")
                if prev is None or float(curve[-1]) < prev["fitness"]:
                    best_tactics["GIDE-Legacy"] = {"idea": idea, "fitness": float(curve[-1])}

            # --- Random Search ---
            gen = DroneIdeaGenerator(rng=random.Random(seed))
            cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
            curve = random_search(gen, cached, budget)
            method_data.setdefault("Random Search", {"curves": [], "finals": [], "aucs": [], "ttf": []})
            method_data["Random Search"]["curves"].append(curve)
            method_data["Random Search"]["finals"].append(float(curve[-1]) if curve else float("inf"))
            metrics = curve_metrics(curve, budget)
            method_data["Random Search"]["aucs"].append(metrics["auc_symlog"])
            method_data["Random Search"]["ttf"].append(metrics["evals_to_feasible"])

            # --- Genetic Algorithm ---
            gen = DroneIdeaGenerator(rng=random.Random(seed))
            cached = CachingSimulator(DroneSimulator(config=config, seed=seed))
            curve, idea = genetic_algorithm(gen, cached, budget, rng=random.Random(seed))
            method_data.setdefault("Genetic Algorithm", {"curves": [], "finals": [], "aucs": [], "ttf": []})
            method_data["Genetic Algorithm"]["curves"].append(curve)
            method_data["Genetic Algorithm"]["finals"].append(float(curve[-1]) if curve else float("inf"))
            metrics = curve_metrics(curve, budget)
            method_data["Genetic Algorithm"]["aucs"].append(metrics["auc_symlog"])
            method_data["Genetic Algorithm"]["ttf"].append(metrics["evals_to_feasible"])
            prev = best_tactics.get("Genetic Algorithm")
            if prev is None or float(curve[-1]) < prev["fitness"]:
                best_tactics["Genetic Algorithm"] = {"idea": idea, "fitness": float(curve[-1])}

        # Per-method summaries.
        summaries: dict[str, dict] = {}
        for method, data in method_data.items():
            finals = data["finals"]
            ci_low, median, ci_high = bootstrap_median_ci(finals, seed=seed_base + 4242)
            feasible_rate = float(np.mean([f < PENALTY for f in finals])) if finals else 0.0
            ttf_values = [t for t in data["ttf"] if t is not None]
            summaries[method] = {
                "final_fitnesses": finals,
                "median_final_fitness": median,
                "median_ci95": [ci_low, ci_high],
                "best_final_fitness": float(min(finals)) if finals else None,
                "feasible_rate": feasible_rate,
                "mean_auc_symlog": float(np.mean([a for a in data["aucs"] if a is not None])) if data["aucs"] else None,
                "median_evals_to_feasible": float(np.median(ttf_values)) if ttf_values else None,
                "frac_runs_feasible": feasible_rate,
            }
            print(
                f"    {method:<20} median={median:.2f} (CI {ci_low:.1f}-{ci_high:.1f}) "
                f"feasible={feasible_rate:.0%} auc={summaries[method]['mean_auc_symlog']:.3f} "
                f"ttf={summaries[method]['median_evals_to_feasible']}"
            )

        # Paired comparisons vs GIDE.
        comparisons: dict[str, dict] = {}
        others = ("Genetic Algorithm", "GIDE-Legacy", "Random Search") if include_legacy else (
            "Genetic Algorithm", "Random Search"
        )
        for other in others:
            if other not in method_data:
                continue
            u_stat, mw_p = mann_whitney_u(method_data["GIDE"]["finals"], method_data[other]["finals"])
            w_stat, wilcoxon_p = wilcoxon_signed_rank(method_data["GIDE"]["finals"], method_data[other]["finals"])
            wtl = win_tie_loss(method_data["GIDE"]["finals"], method_data[other]["finals"])
            comparisons[other] = {
                "mann_whitney_u_for_gide": u_stat,
                "mann_whitney_p": mw_p,
                "wilcoxon_W": w_stat,
                "wilcoxon_p": wilcoxon_p,
                "win_tie_loss": wtl,
            }
            print(
                f"    GIDE vs {other:<18} WTL={wtl['wins']}/{wtl['ties']}/{wtl['losses']} "
                f"Wilcoxon p={wilcoxon_p:.3f} MW p={mw_p:.3f}"
            )

        # Best tactics (params only; validated later across scenarios).
        tactic_info: dict[str, dict] = {}
        for method, entry in best_tactics.items():
            tactic_info[method] = {
                "fitness": entry["fitness"],
                "params": entry["idea"].to_dict(),
                "total_drones": int(entry["idea"].total_drones),
            }

        budget_block = {
            "methods": summaries,
            "comparisons_vs_gide": comparisons,
            "best_tactics": tactic_info,
            "median_curves": {
                method: [float(v) for v in np.median(np.array(data["curves"]), axis=0)]
                for method, data in method_data.items()
            },
        }
        scenario_result["budgets"][str(budget)] = budget_block  # type: ignore[index]

        # Attach curves for plotting; stripped before JSON serialisation.
        curves_map = scenario_result.setdefault("_curves_by_scenario", {})
        assert isinstance(curves_map, dict)
        curves_map[str(budget)] = {
            method: data["curves"] for method, data in method_data.items()
        }

    return scenario_result


def validate_tactics_transfer(
    scenario_results: dict[str, dict], validation_runs: int, seed_base: int, mc_runs: int = 5000
) -> dict:
    """Re-evaluate each scenario's best GIDE/GA tactic in every scenario."""
    print("\n### Cross-scenario transfer of best tactics")
    transfer: dict[str, dict] = {}
    names = list(scenario_results.keys())
    simulators = {
        name: DroneSimulator(config=scenario_config(SCENARIOS[name], validation_runs), seed=seed_base + 555000 + i)
        for i, name in enumerate(names)
    }
    for name, sres in scenario_results.items():
        transfer[name] = {}
        for budget_key, block in sres["budgets"].items():
            transfer[name][budget_key] = {}
            for method, tactic in block.get("best_tactics", {}).items():
                idea = DroneIdea(dict(tactic["params"]))
                probs = {
                    other: float(simulators[other].compute_hit_probability(idea, n_runs=validation_runs))
                    for other in names
                }
                transfer[name][budget_key][method] = {
                    "params": tactic["params"],
                    "total_drones": tactic["total_drones"],
                    "prob_by_scenario": probs,
                    "worst_case_prob": min(probs.values()) if probs else 0.0,
                    "mean_prob": float(np.mean(list(probs.values()))) if probs else 0.0,
                }
                print(
                    f"  [{name}@{budget_key} {method}] drones={tactic['total_drones']} "
                    f"worst={transfer[name][budget_key][method]['worst_case_prob']:.3f} "
                    f"mean={transfer[name][budget_key][method]['mean_prob']:.3f}"
                )
    return transfer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Multi-scenario optimiser benchmark suite.")
    parser.add_argument("--budgets", type=int, nargs="+", default=[150, 500], help="evaluation budgets per method")
    parser.add_argument("--runs", type=int, default=5, help="runs per method per scenario (use >=10 for strong claims)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc-runs", type=int, default=50, help="Monte Carlo runs per evaluation")
    parser.add_argument("--workers", type=int, default=2, help="worker processes for GIDE")
    parser.add_argument(
        "--scenarios", default=",".join(SCENARIOS),
        help="comma-separated subset of: " + ", ".join(SCENARIOS),
    )
    parser.add_argument("--validation-runs", type=int, default=2000, help="runs for cross-scenario tactic validation")
    parser.add_argument("--no-legacy", action="store_true", help="skip the mutation-only GIDE-Legacy control")
    parser.add_argument("--crossover-probability", type=float, default=0.4)
    parser.add_argument("--ils-crossover-probability", type=float, default=0.5)
    parser.add_argument("--elite-pool-size", type=int, default=6)
    parser.add_argument("--crossover-polish-steps", type=int, default=1)
    parser.add_argument("--elite-diversity-size", type=int, default=4)
    parser.add_argument("--restart-from-elite-probability", type=float, default=0.7)
    parser.add_argument("--structured-step-probability", type=float, default=1.0)
    parser.add_argument("--children", type=int, default=5)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--seeds-to-deepen", type=int, default=3)
    parser.add_argument("--multi-parent-depth", type=int, default=1)
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--output", default=os.path.join(here, "scenario_suite_results.json"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(argv)


def run_suite(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    unknown = [s for s in names if s not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}; choose from {sorted(SCENARIOS)}")

    print("=" * 78)
    print(" Multi-scenario benchmark: GIDE vs GA vs Random Search")
    print(f" Scenarios ({len(names)}): {names}")
    print(f" Budgets: {args.budgets} | Runs: {args.runs} | MC runs/eval: {args.mc_runs} | Workers: {args.workers}")
    print("=" * 78)

    results: dict[str, dict] = {}
    for name in names:
        results[name] = run_scenario(
            name, args.budgets, args.runs, args.seed, args.mc_runs, args.workers,
            include_legacy=not args.no_legacy,
            crossover_probability=args.crossover_probability,
            ils_crossover_probability=args.ils_crossover_probability,
            elite_pool_size=args.elite_pool_size,
            crossover_polish_steps=args.crossover_polish_steps,
            elite_diversity_size=args.elite_diversity_size,
            restart_from_elite_probability=args.restart_from_elite_probability,
            structured_step_probability=args.structured_step_probability,
            children_per_step=args.children,
            max_deepening_depth=args.depth,
            num_seeds_to_deepen=args.seeds_to_deepen,
            multi_parent_depth=args.multi_parent_depth,
        )

    transfer = validate_tactics_transfer(results, args.validation_runs, args.seed)

    # Strip plotting payload before serialisation.
    for sres in results.values():
        sres.pop("_curves_by_scenario", None)

    payload = {
        "seed": args.seed,
        "budgets": list(args.budgets),
        "runs_per_method": args.runs,
        "mc_runs_per_evaluation": args.mc_runs,
        "include_legacy": not args.no_legacy,
        "gide_hyperparameters": {
            "crossover_probability": args.crossover_probability,
            "ils_crossover_probability": args.ils_crossover_probability,
            "elite_pool_size": args.elite_pool_size,
            "crossover_polish_steps": args.crossover_polish_steps,
            "elite_diversity_size": args.elite_diversity_size,
            "restart_from_elite_probability": args.restart_from_elite_probability,
            "structured_step_probability": args.structured_step_probability,
            "children_per_step": args.children,
            "max_deepening_depth": args.depth,
            "num_seeds_to_deepen": args.seeds_to_deepen,
            "multi_parent_depth": args.multi_parent_depth,
        },
        "scenarios": results,
        "cross_scenario_transfer": transfer,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\n[suite] Results saved: {args.output}")

    if not args.no_plot:
        plot_path = args.output[:-5] + "_summary.png" if args.output.endswith(".json") else args.output + "_summary.png"
        _plot_summary(results, transfer, args.budgets, plot_path)

    return payload


def _plot_summary(results: dict[str, dict], transfer: dict, budgets: Sequence[int], output: str) -> None:
    """Heatmap of median fitness per scenario/method plus transfer bars."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scenarios = list(results.keys())
        methods = ["GIDE", "GIDE-Legacy", "Genetic Algorithm", "Random Search"]
        colors_map = {
            "GIDE": "#44ff88",
            "GIDE-Legacy": "#99cc88",
            "Genetic Algorithm": "#4488ff",
            "Random Search": "#ff6644",
        }

        fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.6, 1]})
        fig.patch.set_facecolor("#0d1117")

        # Left: per-scenario median curves at the largest budget (symlog).
        ax = axes[0]
        ax.set_facecolor("#0d1117")
        largest = str(max(budgets))
        x = np.arange(1, max(budgets) + 1)
        for method in methods:
            all_curves = []
            for name in scenarios:
                block = results[name]["budgets"].get(largest)
                if block and method in block.get("median_curves", {}):
                    curve = block["median_curves"][method][: max(budgets)]
                    all_curves.append(curve)
            if all_curves:
                median_curve = np.median(np.array(all_curves), axis=0)
                ax.plot(x[: len(median_curve)], median_curve, label=method, color=colors_map[method], linewidth=2)
        ax.axhline(y=PENALTY, color="#ff4444", alpha=0.3, linestyle=":", label="penalty boundary")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("Evaluation calls", color="#aaaaaa")
        ax.set_ylabel("Median best fitness across scenarios", color="#aaaaaa")
        ax.set_title(f"Median convergence at budget {largest}", color="white")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444444", labelcolor="white", fontsize=9)
        ax.grid(alpha=0.15, color="#ffffff")

        # Right: worst-case transfer probability of best tactics per scenario.
        ax2 = axes[1]
        ax2.set_facecolor("#0d1117")
        xpos = np.arange(len(scenarios))
        width = 0.35
        for offset, method in enumerate(("GIDE", "Genetic Algorithm")):
            worsts = []
            for name in scenarios:
                block = transfer.get(name, {}).get(largest, {})
                entry = block.get(method)
                worsts.append(entry["worst_case_prob"] if entry else 0.0)
            ax2.bar(
                xpos + (offset - 0.5) * width, worsts, width=width,
                label=method, color=colors_map[method], alpha=0.85,
            )
        ax2.axhline(y=0.95, color="#ff4444", alpha=0.4, linestyle=":", label="0.95 threshold")
        ax2.set_xticks(xpos)
        ax2.set_xticklabels(scenarios, rotation=45, ha="right", fontsize=8, color="#aaaaaa")
        ax2.set_ylabel("Worst-case hit probability", color="#aaaaaa")
        ax2.set_title("Cross-scenario worst case of best tactics", color="white")
        ax2.tick_params(colors="#aaaaaa")
        for spine in ax2.spines.values():
            spine.set_edgecolor("#333333")
        ax2.legend(facecolor="#1a1a2e", edgecolor="#444444", labelcolor="white", fontsize=9)
        ax2.grid(alpha=0.15, color="#ffffff", axis="y")

        fig.suptitle("Scenario suite: optimiser performance across air-defence regimes", color="white", fontsize=13)
        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[suite] Plot saved: {output}")
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[suite] Plot unavailable: {exc}")


if __name__ == "__main__":
    run_suite()
