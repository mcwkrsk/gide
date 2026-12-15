"""Robustness study: candidate tactics across air-defence scenarios.

A fixed candidate portfolio (grid over attacker/scout counts plus attack
pattern variants) is evaluated under several simulator scenarios
(strengthened/weakened air defence, longer range).  For each scenario the
Pareto front over (fewest drones, highest hit probability) is computed,
as is a *robust* front based on the worst-scenario hit probability --
candidates there stay effective even when the defence changes.

Examples:
    python -m experiments.robustness
    python -m experiments.robustness --validation-runs 500
        --scenarios base,strong_ad,weak_ad,long_range
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone_problem import DroneSimulator
from drone_problem.config import SIM_CONFIG
from drone_problem.idea import DroneIdea

SCENARIOS: dict[str, dict] = {
    "base": {},
    "strong_ad": {"BASE_INTERCEPT_PROB": 0.16, "AD_CHANNELS_PER_SECTOR": 3, "INTERCEPTOR_STOCK": 160},
    "weak_ad": {"BASE_INTERCEPT_PROB": 0.08, "INTERCEPTOR_STOCK": 50},
    "long_range": {"START_RADIUS": 260.0, "DETECTION_RADIUS": 100.0},
}


def candidate_portfolio() -> list[dict]:
    """Fixed strong-parameter grid: attacker/scout counts + pattern variants."""
    base = {
        "scout_formation": "wedge",
        "attack_pattern": "frontal",
        "altitude": 60.0,
        "approach_speed": 20.0,
        "evasion_maneuver": "barrel",
        "use_decoy": True,
    }
    candidates: list[dict] = []
    for attackers in range(2, 9):
        for scouts in range(1, 4):
            candidates.append(
                {**base, "attack_drones": attackers, "num_scout_drones": scouts}
            )
    # Pattern variants at a mid-size point (frontal already in the grid).
    for pattern in ("flank", "pincer", "swarm"):
        candidates.append(
            {**base, "attack_drones": 4, "num_scout_drones": 2, "attack_pattern": pattern}
        )
    return candidates


def pareto_front(rows: list[dict], prob_key: str) -> list[dict]:
    """Nondominated rows: minimise ``total_drones``, maximise ``prob_key``.

    A row is dominated when another row uses no more drones and reaches a
    strictly higher probability (ties in probability keep the cheaper row,
    and equal rows keep the first).
    """
    ordered = sorted(rows, key=lambda r: (r["total_drones"], -r[prob_key]))
    front: list[dict] = []
    best_prob = -1.0
    for row in ordered:
        prob = float(row[prob_key])
        if prob > best_prob + 1e-12:
            front.append(row)
            best_prob = prob
    return front


def evaluate_portfolio(candidates, scenario_names, runs: int, seed: int) -> list[dict]:
    """Score every candidate in every scenario; return annotated rows."""
    rows: list[dict] = []
    simulators = {}
    for idx, name in enumerate(scenario_names):
        config = dict(SIM_CONFIG)
        config.update(SCENARIOS[name])
        simulators[name] = DroneSimulator(config=config, seed=seed + idx * 7919)

    for cand in candidates:
        idea = DroneIdea(dict(cand))
        row = dict(cand)
        row["total_drones"] = idea.total_drones
        probs = {}
        for name in scenario_names:
            prob = simulators[name].compute_hit_probability(idea, n_runs=runs)
            row[f"prob_{name}"] = prob
            probs[name] = prob
        row["worst_case_prob"] = min(probs.values()) if probs else 0.0
        rows.append(row)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Candidate robustness across air-defence scenarios.")
    parser.add_argument("--validation-runs", type=int, default=500, help="Monte Carlo runs per candidate/scenario")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenarios", default=",".join(SCENARIOS),
        help="comma-separated subset of: " + ", ".join(SCENARIOS),
    )
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--output", default=os.path.join(here, "robustness_results.json"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(argv)


def run_robustness(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    scenario_names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    unknown = [s for s in scenario_names if s not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}; choose from {sorted(SCENARIOS)}")

    candidates = candidate_portfolio()
    print("=" * 72)
    print(" Robustness of the candidate portfolio across scenarios")
    print(f" Candidates: {len(candidates)} | Scenarios: {scenario_names} | Runs: {args.validation_runs}")
    print("=" * 72)

    rows = evaluate_portfolio(candidates, scenario_names, args.validation_runs, args.seed)

    fronts = {}
    for name in scenario_names:
        front = pareto_front(rows, f"prob_{name}")
        fronts[name] = front
        print(f"\nPareto front [{name}]:")
        for row in front:
            print(
                f"  drones={row['total_drones']:>2}  P={row[f'prob_{name}']:.3f}  "
                f"attackers={row['attack_drones']} scouts={row['num_scout_drones']} "
                f"pattern={row['attack_pattern']}"
            )

    robust_front = pareto_front(rows, "worst_case_prob")
    print("\nRobust Pareto front (worst-scenario probability):")
    for row in robust_front:
        print(
            f"  drones={row['total_drones']:>2}  worst P={row['worst_case_prob']:.3f}  "
            f"attackers={row['attack_drones']} scouts={row['num_scout_drones']} "
            f"pattern={row['attack_pattern']}"
        )

    def slim(front_rows):
        return [
            {
                "params": {k: r[k] for k in candidates[0]},
                "total_drones": r["total_drones"],
                "worst_case_prob": r["worst_case_prob"],
                **{f"prob_{n}": r[f"prob_{n}"] for n in scenario_names},
            }
            for r in front_rows
        ]

    payload = {
        "seed": args.seed,
        "validation_runs": args.validation_runs,
        "scenarios": {name: SCENARIOS[name] for name in scenario_names},
        "candidates": candidates,
        "results": rows,
        "pareto_by_scenario": {name: slim(fronts[name]) for name in scenario_names},
        "pareto_robust": slim(robust_front),
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\n[robustness] Results saved: {args.output}")

    if not args.no_plot:
        plot_path = args.output[:-5] + "_pareto.png" if args.output.endswith(".json") else args.output + "_pareto.png"
        _plot_pareto(rows, robust_front, scenario_names, plot_path)

    return payload


def _plot_pareto(rows, robust_front, scenario_names, output: str) -> None:
    """Scatter of (drones, hit probability) per scenario with the robust front."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")
        colors = ["#44ff88", "#ff6644", "#4488ff", "#ffcc44"]
        for idx, name in enumerate(scenario_names):
            xs = [r["total_drones"] for r in rows]
            ys = [r[f"prob_{name}"] for r in rows]
            ax.scatter(xs, ys, label=name, color=colors[idx % len(colors)], alpha=0.7, s=36)
        front_sorted = sorted(robust_front, key=lambda r: r["total_drones"])
        ax.plot(
            [r["total_drones"] for r in front_sorted],
            [r["worst_case_prob"] for r in front_sorted],
            color="white", linewidth=2, marker="o", label="robust front (worst case)",
        )
        ax.axhline(
            y=float(SIM_CONFIG["SUCCESS_THRESHOLD"]), color="#ff4444",
            alpha=0.4, linestyle=":", label="0.95 threshold",
        )
        ax.set_xlabel("Total drones deployed (cost)", color="#aaaaaa", fontsize=11)
        ax.set_ylabel("Hit probability", color="#aaaaaa", fontsize=11)
        ax.set_title("Candidate robustness across air-defence scenarios", color="white", fontsize=13)
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444444", labelcolor="white", fontsize=10)
        ax.grid(alpha=0.15, color="#ffffff")
        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[robustness] Plot saved: {output}")
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[robustness] Plot unavailable: {exc}")


if __name__ == "__main__":
    run_robustness()
