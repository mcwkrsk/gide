"""Plot the convergence curve stored in a ``gide_result.json`` file.

Examples:
    python -m experiments.plot_results
    python -m experiments.plot_results path/to/result.json --output curve.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):  # direct script execution fallback
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_from_json(json_path: str, output_path: str | None = None) -> None:
    """Load a result file and draw its best-fitness convergence curve."""
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[plot] matplotlib is not installed.")
        return

    curve = data.get("convergence_curve", [])
    if not curve:
        print("[plot] The result file contains no convergence curve.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    x = np.arange(1, len(curve) + 1)
    ax.plot(x, curve, color="#44ff88", linewidth=2)
    ax.fill_between(x, curve, alpha=0.15, color="#44ff88")
    ax.axhline(y=1000, color="#ff4444", alpha=0.3, linestyle=":", label="Feasibility penalty boundary")

    validation = data.get("validation", {})
    hit = validation.get("hit_probability", data.get("hit_probability", "?"))
    ax.set_title(
        f"GIDE convergence | fitness={data.get('fitness', data.get('best_kpi', '?'))} | validated P={hit}",
        color="white", fontsize=12,
    )
    ax.set_xlabel("Evaluation calls", color="#aaaaaa")
    ax.set_ylabel("Best fitness", color="#aaaaaa")
    ax.set_yscale("symlog", linthresh=10)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
    ax.grid(alpha=0.12, color="#ffffff")

    out = output_path or os.path.join(os.path.dirname(os.path.abspath(json_path)), "gide_convergence.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"[plot] Saved: {out}")
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot a GIDE convergence curve from JSON.")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("json_path", nargs="?", default=os.path.join(here, "gide_result.json"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    if not os.path.exists(args.json_path):
        print(f"[plot] File not found: {args.json_path}. Run experiments.run_gide first.")
        return
    plot_from_json(args.json_path, args.output)


if __name__ == "__main__":
    main()
