"""
Визуализация результатов из сохранённого JSON-файла.

Запуск:
    python experiments/plot_results.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_from_json(json_path: str) -> None:
    """Загружает результат из JSON и строит кривую сходимости."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        curve = data.get("convergence_curve", [])
        if not curve:
            print("[plot] Кривая сходимости отсутствует в JSON.")
            return

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")

        x = np.arange(1, len(curve) + 1)
        ax.plot(x, curve, color="#44ff88", linewidth=2)
        ax.fill_between(x, curve, alpha=0.15, color="#44ff88")

        final_kpi = data.get("best_kpi", "?")
        hit_prob = data.get("hit_probability", "?")
        ax.axhline(y=1000, color="#ff4444", alpha=0.3, linestyle=":", label="Граница штрафа")
        ax.set_title(
            f"Сходимость GIDE | KPI={final_kpi} дронов | P={hit_prob}",
            color="white", fontsize=12
        )
        ax.set_xlabel("Симуляции", color="#aaaaaa")
        ax.set_ylabel("Лучший KPI", color="#aaaaaa")
        ax.tick_params(colors="#888888")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
        ax.grid(alpha=0.12, color="#ffffff")

        out = os.path.join(os.path.dirname(json_path), "gide_convergence.png")
        plt.tight_layout()
        plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"[plot] Сохранено: {out}")
        plt.close()
    except ImportError:
        print("[plot] matplotlib не установлен.")


if __name__ == "__main__":
    default = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "gide_result.json"
    )
    path = sys.argv[1] if len(sys.argv) > 1 else default
    if os.path.exists(path):
        plot_from_json(path)
    else:
        print(f"[plot] Файл не найден: {path}. Сначала запустите run_gide.py")
