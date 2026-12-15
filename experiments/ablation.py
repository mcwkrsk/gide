"""Ablation study: one-factor-at-a-time sensitivity of GIDE hyperparameters.

Each factor level is run with a fixed evaluation budget over several seeds;
the baseline configuration (the ``run_gide`` defaults) appears inside every
factor sweep.  The summary JSON records, per level, the median final fitness,
feasible rate, mean validated hit probability, and resource use.

Examples:
    python -m experiments.ablation
    python -m experiments.ablation --budget 100 --mc-runs 50 --seeds 42 1051 2060
    python -m experiments.ablation --budget 25 --mc-runs 10 --seeds 42 \
        --factors mutation_probability
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys

import numpy as np

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, cast

from drone_problem import DroneIdea, DroneIdeaGenerator, DroneSimulator
from drone_problem.config import SIM_CONFIG
from gide import GIDE, CachingSimulator

# Baseline hyperparameters (mirrors experiments/run_gide.py defaults).
BASELINE: dict[str, Any] = {
    "mutation_probability": 0.2,
    "children": 5,
    "depth": 5,
    "restarts": 3,
    "seeds_to_deepen": 3,
}

FACTORS: dict[str, list[Any]] = {
    "mutation_probability": [0.0, 0.1, 0.2, 0.4],
    "children": [3, 5, 10],
    "depth": [3, 5, 8],
    "restarts": [0, 3, 5],
    "seeds_to_deepen": [1, 3, 8],
}


def run_one(overrides: dict[str, Any], seed: int, budget: int, mc_runs: int, n_workers: int = 1) -> dict:
    """Run GIDE once with ``BASELINE`` merged with ``overrides``."""
    params = dict(BASELINE)
    params.update(overrides)

    config = dict(SIM_CONFIG)
    config["NUM_MONTE_CARLO_RUNS"] = mc_runs
    generator = DroneIdeaGenerator(rng=random.Random(seed))
    simulator = CachingSimulator(DroneSimulator(config=config, seed=seed))
    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=8,
        max_deepening_depth=int(params["depth"]),
        mutation_probability=float(params["mutation_probability"]),
        num_children_per_step=int(params["children"]),
        maximize_kpi=False,
        verbose=False,
        max_evaluations=budget,
        max_restarts=int(params["restarts"]),
        num_seeds_to_deepen=int(params["seeds_to_deepen"]),
        rng=random.Random(seed + 777),
        n_workers=n_workers,
    )
    best = cast(DroneIdea, gide.run())
    detailed = simulator.evaluate_detailed(best)
    return {
        "seed": seed,
        "final_fitness": float(detailed.fitness),
        "feasible": bool(detailed.feasible),
        "hit_probability": float(detailed.metrics["hit_probability"]),
        "total_drones": int(best.total_drones),
        "evaluations_used": gide.evaluations_used,
        "unique_simulations": simulator.misses,
    }


def summarize(runs: list[dict]) -> dict:
    """Aggregate a list of per-run diagnostics."""
    fitnesses = [r["final_fitness"] for r in runs]
    return {
        "runs": runs,
        "median_final_fitness": float(statistics.median(fitnesses)) if fitnesses else None,
        "mean_final_fitness": float(statistics.mean(fitnesses)) if fitnesses else None,
        "feasible_rate": float(np.mean([r["feasible"] for r in runs])) if runs else 0.0,
        "mean_hit_probability": float(np.mean([r["hit_probability"] for r in runs])) if runs else 0.0,
        "mean_evaluations_used": float(np.mean([r["evaluations_used"] for r in runs])) if runs else 0.0,
        "mean_unique_simulations": float(np.mean([r["unique_simulations"] for r in runs])) if runs else 0.0,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ablation study over GIDE hyperparameters.")
    parser.add_argument("--budget", type=int, default=150, help="evaluation calls per run")
    parser.add_argument("--mc-runs", type=int, default=50, help="Monte Carlo runs per evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1051, 2060])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--factors", default=",".join(FACTORS),
        help="comma-separated subset of: " + ", ".join(FACTORS),
    )
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--output", default=os.path.join(here, "ablation_results.json"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(argv)


def run_ablation(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    factor_names = [f.strip() for f in args.factors.split(",") if f.strip()]
    unknown = [f for f in factor_names if f not in FACTORS]
    if unknown:
        raise ValueError(f"unknown factors: {unknown}; choose from {sorted(FACTORS)}")

    print("=" * 72)
    print(" GIDE ablation (one factor at a time around the baseline)")
    print(f" Baseline: {BASELINE}")
    print(f" Budget: {args.budget} evaluations | MC runs: {args.mc_runs} | Seeds: {args.seeds}")
    print("=" * 72)

    results: dict[str, dict[str, dict]] = {}
    for factor in factor_names:
        results[factor] = {}
        print(f"\nFactor: {factor}")
        for value in FACTORS[factor]:
            runs = [
                run_one({factor: value}, seed, args.budget, args.mc_runs, n_workers=args.workers)
                for seed in args.seeds
            ]
            summary = summarize(runs)
            results[factor][str(value)] = summary
            print(
                f"  {factor}={value!s:<6} median fitness = {summary['median_final_fitness']:.2f} | "
                f"feasible = {summary['feasible_rate']:.0%} | "
                f"mean P(hit) = {summary['mean_hit_probability']:.3f}"
            )

    payload = {
        "baseline": BASELINE,
        "budget_evaluations": args.budget,
        "mc_runs_per_evaluation": args.mc_runs,
        "seeds": list(args.seeds),
        "factors": results,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n[ablation] Summary saved: {args.output}")

    if not args.no_plot:
        plot_path = args.output[:-5] + "_plot.png" if args.output.endswith(".json") else args.output + "_plot.png"
        _plot_ablation(results, plot_path)

    return payload


def _plot_ablation(results: dict[str, dict[str, dict]], output: str) -> None:
    """Bar charts of median fitness per factor level (symlog scale)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4), squeeze=False)
        fig.patch.set_facecolor("#0d1117")
        for ax, (factor, levels) in zip(axes[0], results.items(), strict=True):
            values = list(levels.keys())
            medians = [levels[v]["median_final_fitness"] for v in values]
            ax.set_facecolor("#0d1117")
            ax.bar(values, medians, color="#44ff88", alpha=0.85)
            ax.set_title(factor, color="white", fontsize=11)
            ax.set_xlabel("value", color="#aaaaaa")
            ax.set_ylabel("median fitness", color="#aaaaaa")
            ax.set_yscale("symlog", linthresh=10)
            ax.tick_params(colors="#aaaaaa")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333333")
            ax.grid(alpha=0.15, color="#ffffff", axis="y")
        fig.suptitle("GIDE ablation: median final fitness (lower is better)", color="white")
        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[ablation] Plot saved: {output}")
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[ablation] Plot unavailable: {exc}")


if __name__ == "__main__":
    run_ablation()
