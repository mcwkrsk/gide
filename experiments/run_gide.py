"""Run GIDE on the drone-swarm problem and validate the winner independently.

Examples:
    python -m experiments.run_gide
    python -m experiments.run_gide --seed 7 --max-evaluations 300 --restarts 8
    python experiments/run_gide.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.config import SIM_CONFIG
from gide import GIDE, CachingSimulator


def wilson_interval(probability: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = min(1.0, max(0.0, probability))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Optimise drone-swarm tactics with GIDE.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-ideas", type=int, default=8)
    parser.add_argument("--seeds-to-deepen", type=int, default=3)
    parser.add_argument("--children", type=int, default=5)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--mutation-probability", type=float, default=0.2)
    parser.add_argument("--restarts", type=int, default=5, help="ILS perturbations after deepening")
    parser.add_argument("--max-evaluations", type=int, default=None, help="evaluation-call budget")
    parser.add_argument("--mc-runs", type=int, default=200, help="Monte Carlo runs per evaluation")
    parser.add_argument("--validation-runs", type=int, default=5000, help="independent validation runs")
    parser.add_argument("--workers", type=int, default=1, help="worker processes for child evaluation")
    parser.add_argument("--checkpoint", default=None, help="checkpoint JSON path (written after every phase)")
    parser.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
    parser.add_argument("--output", default=None, help="result JSON path")
    parser.add_argument("--no-plot", action="store_true", help="skip trajectory plot")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    verbose = not args.quiet
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    config = dict(SIM_CONFIG)
    config["NUM_MONTE_CARLO_RUNS"] = args.mc_runs

    generator = DroneIdeaGenerator(rng=random.Random(args.seed))
    base_simulator = DroneSimulator(config=config, seed=args.seed)
    simulator = CachingSimulator(base_simulator)

    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=args.initial_ideas,
        max_deepening_depth=args.depth,
        mutation_probability=args.mutation_probability,
        num_children_per_step=args.children,
        maximize_kpi=False,
        verbose=verbose,
        max_evaluations=args.max_evaluations,
        max_restarts=args.restarts,
        num_seeds_to_deepen=args.seeds_to_deepen,
        rng=random.Random(args.seed + 1),
        n_workers=args.workers,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
    )

    print("=" * 64)
    print(" GIDE: drone-swarm tactic optimisation")
    print("=" * 64)
    best_idea = gide.run()
    selection = simulator.evaluate_detailed(best_idea)

    # Independent validation: fresh simulator, different base seed, many runs.
    validation_config = dict(SIM_CONFIG)
    validation_config["NUM_MONTE_CARLO_RUNS"] = args.validation_runs
    validation_simulator = DroneSimulator(config=validation_config, seed=args.seed + 999983)
    validation = validation_simulator.evaluate_detailed(best_idea)
    val_prob = float(validation.metrics["hit_probability"])
    ci_low, ci_high = wilson_interval(val_prob, args.validation_runs)
    threshold = float(SIM_CONFIG["SUCCESS_THRESHOLD"])

    print("\n" + "=" * 64)
    print(" BEST TACTIC FOUND")
    print("=" * 64)
    for param, value in best_idea.params.items():
        print(f"  {param:<22}: {value}")
    print(f"\n  {'Total drones (cost)':<22}: {best_idea.total_drones}")
    print(f"  {'Selection fitness':<22}: {selection.fitness:.4f}")
    print(f"  {'Selection hit prob.':<22}: {float(selection.metrics['hit_probability']):.3f}")
    print(f"  {'Validation hit prob.':<22}: {val_prob:.3f} (95% CI {ci_low:.3f}-{ci_high:.3f})")
    feasible_label = f"Feasible (>={threshold:.2f})?"
    print(f"  {feasible_label:<22} {'YES' if validation.feasible else 'NO'}")
    print(f"  {'Evaluation calls':<22}: {gide.evaluations_used}")
    print(f"  {'Unique simulations':<22}: {simulator.misses}")
    print(f"  {simulator.stats()}")
    print("=" * 64)

    result = {
        "algorithm": "GIDE",
        "seed": args.seed,
        "fitness": selection.fitness,
        "feasible": bool(validation.feasible),
        "hit_probability": round(float(selection.metrics["hit_probability"]), 4),
        "validation": {
            "hit_probability": round(val_prob, 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
            "runs": args.validation_runs,
            "feasible": bool(validation.feasible),
        },
        "total_drones": best_idea.total_drones,
        "attacker_count": best_idea.attacker_count,
        "scout_count": best_idea.scout_count,
        "params": best_idea.to_dict(),
        "evaluations_used": gide.evaluations_used,
        "simulations_used": simulator.misses,
        "workers": args.workers,
        "convergence_curve": gide.get_convergence_curve(),
    }

    output_path = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "gide_result.json"
    )
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\n[run_gide] Result saved: {output_path}")

    if not args.no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            from drone_problem.visualize import plot_static_trajectories

            plot_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "best_trajectory.png"
            )
            plot_static_trajectories(
                best_idea,
                base_simulator,
                title=f"Best tactic | Drones: {best_idea.total_drones} | P={val_prob:.2f}",
                save_path=plot_path,
                show=False,
            )
            print(f"[run_gide] Trajectory plot: {plot_path}")
        except Exception as exc:  # visualisation is optional
            print(f"[run_gide] Plot unavailable: {exc}")

    return best_idea


if __name__ == "__main__":
    main()
