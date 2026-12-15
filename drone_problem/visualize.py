"""Visualisation of drone-swarm trajectories (static plots and animation).

Colour code: green = attacker still flying at the end of the run,
red = attacker destroyed, blue = scout still flying, purple = scout
destroyed.  Scouts are always the first ``num_scout_drones`` drones in
the simulator's ordering.
"""

from __future__ import annotations

import logging

import numpy as np

try:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    HAS_MPL = True
except ImportError:  # pragma: no cover - matplotlib is optional at runtime
    HAS_MPL = False

logger = logging.getLogger(__name__)


def _drone_colors(idea, survived: list[bool]) -> list[str]:
    n_scouts = int(idea.params.get("num_scout_drones", 0))
    colors = []
    for i, alive in enumerate(survived):
        if i < n_scouts:
            colors.append("#44aaff" if alive else "#aa77ff")
        else:
            colors.append("#44ff88" if alive else "#ff4444")
    return colors


def animate_trajectory(idea, simulator, save_gif: str | None = None, show: bool = True) -> None:
    """Animate one simulated run; optionally save it as a GIF."""
    if not HAS_MPL:
        logger.warning("matplotlib is not installed; visualisation unavailable.")
        return
    trajectories, survived, target_positions = simulator.simulate_trajectory_with_target(idea)
    _animate(
        trajectories, survived, simulator.cfg, idea,
        save_gif=save_gif, show=show, target_positions=target_positions,
    )


def plot_static_trajectories(
    idea,
    simulator,
    title: str = "Drone Swarm Trajectories",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Plot all trajectories of one run; optionally save a PNG."""
    if not HAS_MPL:
        logger.warning("matplotlib is not installed; visualisation unavailable.")
        return

    trajectories, survived, target_positions = simulator.simulate_trajectory_with_target(idea)
    cfg = simulator.cfg
    colors = _drone_colors(idea, survived)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    detect_circle = plt.Circle((0, 0), cfg["DETECTION_RADIUS"], color="#ff4444", alpha=0.15, fill=True)
    detect_border = plt.Circle(
        (0, 0), cfg["DETECTION_RADIUS"], color="#ff4444", alpha=0.5,
        fill=False, linewidth=1.5, linestyle="--",
    )
    ax.add_patch(detect_circle)
    ax.add_patch(detect_border)

    final_target = target_positions[-1] if target_positions else np.array([0.0, 0.0])
    if len(target_positions) > 1:
        tpath = np.array(target_positions)
        ax.plot(
            tpath[:, 0], tpath[:, 1], color="#ff8800", alpha=0.5,
            linestyle="--", linewidth=1.2, label="Target path",
        )
    target_circle = plt.Circle(
        (float(final_target[0]), float(final_target[1])),
        cfg["TARGET_HIT_RADIUS"], color="#ff8800", alpha=0.9, zorder=5,
    )
    ax.add_patch(target_circle)
    ax.plot(
        float(final_target[0]), float(final_target[1]), "x", color="white",
        markersize=12, zorder=6, markeredgewidth=2,
    )

    for i, traj in enumerate(trajectories):
        if not traj:
            continue
        pts = np.array(traj)
        color = colors[i]
        alpha = 0.9 if survived[i] else 0.5
        ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=alpha, linewidth=1.5)
        ax.plot(pts[0, 0], pts[0, 1], "o", color=color, markersize=6)
        ax.plot(pts[-1, 0], pts[-1, 1], "^" if survived[i] else "x", color=color, markersize=8, markeredgewidth=2)

    lim = cfg["START_RADIUS"] * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title, color="white", fontsize=13, pad=10)
    ax.set_xlabel("X (m)", color="#888888")
    ax.set_ylabel("Y (m)", color="#888888")
    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    legend_elements = [
        mpatches.Patch(color="#44ff88", label="Attacker flying"),
        mpatches.Patch(color="#ff4444", label="Attacker destroyed"),
        mpatches.Patch(color="#44aaff", label="Scout flying"),
        mpatches.Patch(color="#aa77ff", label="Scout destroyed"),
        mpatches.Patch(color="#ff4444", alpha=0.3, label="Air-defence zone"),
        mpatches.Patch(color="#ff8800", label="Target"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white")

    p = idea.params
    info = (
        f"Drones: {idea.total_drones} | Pattern: {p['attack_pattern']} | "
        f"Maneuver: {p['evasion_maneuver']} | Altitude: {p['altitude']:.0f} m"
    )
    ax.text(0.01, 0.01, info, transform=ax.transAxes, color="#aaaaaa", fontsize=9, verticalalignment="bottom")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info("Saved trajectory plot: %s", save_path)
    if show:
        plt.show()
    plt.close()


def _animate(
    trajectories, survived, cfg, idea,
    save_gif: str | None = None, show: bool = True, target_positions=None,
) -> None:
    """Internal animation builder."""
    max_steps = max(len(t) for t in trajectories) if trajectories else 1
    colors = _drone_colors(idea, survived)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    lim = cfg["START_RADIUS"] * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title("GIDE: Drone Swarm Simulation", color="white", fontsize=12)

    detect_c = plt.Circle((0, 0), cfg["DETECTION_RADIUS"], color="#ff4444", alpha=0.12, fill=True)
    detect_b = plt.Circle(
        (0, 0), cfg["DETECTION_RADIUS"], color="#ff4444", alpha=0.4,
        fill=False, linestyle="--",
    )
    ax.add_patch(detect_c)
    ax.add_patch(detect_b)
    target_c = plt.Circle((0, 0), cfg["TARGET_HIT_RADIUS"], color="#ff8800", alpha=0.9, zorder=5)
    ax.add_patch(target_c)
    target_cross = ax.plot(0, 0, "x", color="white", markersize=10, zorder=6, markeredgewidth=2)[0]

    lines = [ax.plot([], [], color=colors[i], alpha=0.7, linewidth=1.2)[0] for i in range(len(trajectories))]
    dots = [ax.plot([], [], "o", color=colors[i], markersize=7)[0] for i in range(len(trajectories))]
    step_text = ax.text(0.01, 0.97, "", transform=ax.transAxes, color="#aaaaaa", fontsize=9, verticalalignment="top")

    def init():
        for line, dot in zip(lines, dots, strict=True):
            line.set_data([], [])
            dot.set_data([], [])
        return lines + dots + [step_text, target_cross, target_c]

    def update(frame):
        for line, dot, traj in zip(lines, dots, trajectories, strict=True):
            if not traj:
                continue
            t = min(frame, len(traj) - 1)
            pts = np.array(traj[: t + 1])
            line.set_data(pts[:, 0], pts[:, 1])
            dot.set_data([pts[-1, 0]], [pts[-1, 1]])
        step_text.set_text(f"Step: {frame}/{max_steps - 1}")
        if target_positions:
            tpos = target_positions[min(frame, len(target_positions) - 1)]
            target_c.set_center((float(tpos[0]), float(tpos[1])))
            target_cross.set_data([float(tpos[0])], [float(tpos[1])])
        return lines + dots + [step_text, target_cross, target_c]

    ani = FuncAnimation(fig, update, frames=max_steps, init_func=init, blit=True, interval=30)

    if save_gif:
        writer = PillowWriter(fps=30)
        ani.save(save_gif, writer=writer)
        logger.info("GIF saved: %s", save_gif)

    if show:
        plt.show()
    plt.close()
