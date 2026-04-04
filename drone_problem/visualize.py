"""
Визуализация траекторий роя дронов.
"""
from typing import List, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.animation import FuncAnimation, PillowWriter
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def animate_trajectory(
    idea,
    simulator,
    save_gif: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Анимирует траектории дронов в одной симуляции.
    
    Args:
        idea: DroneIdea — тактика для визуализации.
        simulator: DroneSimulator — симулятор (для получения траекторий).
        save_gif: Путь для сохранения GIF (None — не сохранять).
        show: Показывать ли окно.
    """
    if not HAS_MPL:
        print("[visualize] matplotlib не установлен, визуализация недоступна.")
        return

    trajectories, survived = simulator.simulate_trajectory(idea)
    _animate(trajectories, survived, simulator.cfg, save_gif=save_gif, show=show)


def plot_static_trajectories(
    idea,
    simulator,
    title: str = "Drone Swarm Trajectories",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Статическое изображение всех траекторий дронов.
    
    Args:
        idea: DroneIdea — тактика.
        simulator: DroneSimulator — симулятор.
        title: Заголовок графика.
        save_path: Путь для сохранения PNG.
        show: Показывать ли окно.
    """
    if not HAS_MPL:
        print("[visualize] matplotlib не установлен, визуализация недоступна.")
        return

    trajectories, survived = simulator.simulate_trajectory(idea)
    cfg = simulator.cfg

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    # Зона ПВО
    detect_circle = plt.Circle(
        (0, 0), cfg["DETECTION_RADIUS"],
        color="#ff4444", alpha=0.15, fill=True
    )
    detect_border = plt.Circle(
        (0, 0), cfg["DETECTION_RADIUS"],
        color="#ff4444", alpha=0.5, fill=False, linewidth=1.5, linestyle="--"
    )
    ax.add_patch(detect_circle)
    ax.add_patch(detect_border)

    # Цель
    target_circle = plt.Circle(
        (0, 0), cfg["TARGET_HIT_RADIUS"],
        color="#ff8800", alpha=0.9, zorder=5
    )
    ax.add_patch(target_circle)
    ax.plot(0, 0, "x", color="white", markersize=12, zorder=6, markeredgewidth=2)

    # Траектории
    for i, traj in enumerate(trajectories):
        if not traj:
            continue
        pts = np.array(traj)
        color = "#44ff88" if survived[i] else "#ff4444"
        alpha = 0.9 if survived[i] else 0.5
        ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=alpha, linewidth=1.5)
        ax.plot(pts[0, 0], pts[0, 1], "o", color=color, markersize=6)
        ax.plot(pts[-1, 0], pts[-1, 1], "^" if survived[i] else "x",
                color=color, markersize=8, markeredgewidth=2)

    # Оформление
    lim = cfg["START_RADIUS"] * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title, color="white", fontsize=13, pad=10)
    ax.set_xlabel("X (м)", color="#888888")
    ax.set_ylabel("Y (м)", color="#888888")
    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    # Легенда
    legend_elements = [
        mpatches.Patch(color="#44ff88", label="Дрон достиг цели"),
        mpatches.Patch(color="#ff4444", label="Дрон сбит"),
        mpatches.Patch(color="#ff4444", alpha=0.3, label="Зона ПВО"),
        mpatches.Patch(color="#ff8800", label="Цель"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white")

    # Параметры тактики
    p = idea.params
    info = (
        f"Дронов: {idea.total_drones} | "
        f"Атака: {p['attack_pattern']} | "
        f"Манёвр: {p['evasion_maneuver']} | "
        f"Высота: {p['altitude']:.0f}м"
    )
    ax.text(0.01, 0.01, info, transform=ax.transAxes,
            color="#aaaaaa", fontsize=9, verticalalignment="bottom")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[visualize] Сохранено: {save_path}")
    if show:
        plt.show()
    plt.close()


def _animate(
    trajectories: List[List[np.ndarray]],
    survived: List[bool],
    cfg: dict,
    save_gif: Optional[str] = None,
    show: bool = True,
) -> None:
    """Внутренняя функция создания анимации."""
    max_steps = max(len(t) for t in trajectories) if trajectories else 1
    num_drones = len(trajectories)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    lim = cfg["START_RADIUS"] * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title("GIDE: Drone Swarm Simulation", color="white", fontsize=12)

    # Статические элементы
    detect_c = plt.Circle((0,0), cfg["DETECTION_RADIUS"],
                           color="#ff4444", alpha=0.12, fill=True)
    detect_b = plt.Circle((0,0), cfg["DETECTION_RADIUS"],
                           color="#ff4444", alpha=0.4, fill=False, linestyle="--")
    ax.add_patch(detect_c)
    ax.add_patch(detect_b)
    target_c = plt.Circle((0,0), cfg["TARGET_HIT_RADIUS"],
                           color="#ff8800", alpha=0.9, zorder=5)
    ax.add_patch(target_c)
    ax.plot(0, 0, "x", color="white", markersize=10, zorder=6, markeredgewidth=2)

    # Линии и маркеры дронов
    colors = ["#44ff88" if survived[i] else "#ff6666" for i in range(num_drones)]
    lines = [ax.plot([], [], color=colors[i], alpha=0.7, linewidth=1.2)[0]
             for i in range(num_drones)]
    dots = [ax.plot([], [], "o", color=colors[i], markersize=7)[0]
            for i in range(num_drones)]

    step_text = ax.text(0.01, 0.97, "", transform=ax.transAxes,
                        color="#aaaaaa", fontsize=9, verticalalignment="top")

    def init():
        for line, dot in zip(lines, dots):
            line.set_data([], [])
            dot.set_data([], [])
        return lines + dots + [step_text]

    def update(frame):
        for i, (traj, line, dot) in enumerate(zip(trajectories, lines, dots)):
            if not traj:
                continue
            t = min(frame, len(traj) - 1)
            pts = np.array(traj[:t+1])
            line.set_data(pts[:, 0], pts[:, 1])
            dot.set_data([pts[-1, 0]], [pts[-1, 1]])
        step_text.set_text(f"Шаг: {frame}/{max_steps-1}")
        return lines + dots + [step_text]

    ani = FuncAnimation(
        fig, update, frames=max_steps,
        init_func=init, blit=True, interval=30
    )

    if save_gif:
        writer = PillowWriter(fps=30)
        ani.save(save_gif, writer=writer)
        print(f"[visualize] GIF сохранён: {save_gif}")

    if show:
        plt.show()
    plt.close()
