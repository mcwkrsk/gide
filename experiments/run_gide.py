"""
Основной скрипт запуска алгоритма GIDE для оптимизации тактики роя дронов.

Запуск:
    python experiments/run_gide.py
"""
import json
import os
import sys
import random

import numpy as np

# Добавляем корень проекта в путь поиска
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gide import GIDE, CachingSimulator
from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.idea import DroneIdea

# Воспроизводимость
random.seed(42)
np.random.seed(42)


def main():
    print("=" * 60)
    print(" GIDE: Оптимизация тактики роя дронов")
    print("=" * 60)

    # --- Инициализация компонентов ---
    generator = DroneIdeaGenerator()
    base_simulator = DroneSimulator(seed=42)
    simulator = CachingSimulator(base_simulator)

    # --- Настройка GIDE ---
    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=8,
        max_deepening_depth=5,
        mutation_probability=0.2,
        num_children_per_step=5,
        maximize_kpi=False,
        verbose=True,
    )

    # --- Запуск ---
    print("\n[RUN] Запуск GIDE...")
    best_idea = gide.run()

    # --- Итоговая оценка ---
    final_kpi = base_simulator.evaluate(best_idea)
    hit_prob = base_simulator.compute_hit_probability(best_idea)

    print("\n" + "=" * 60)
    print(" ЛУЧШАЯ НАЙДЕННАЯ ТАКТИКА")
    print("=" * 60)
    for param, value in best_idea.params.items():
        print(f"  {param:<22}: {value}")
    print(f"\n  {'KPI (дронов)':<22}: {int(final_kpi) if final_kpi < 1000 else 'ШТРАФ'}")
    print(f"  {'Вероятность поражения':<22}: {hit_prob:.3f}")
    print(f"  {'Гарантия (≥0.95)?':<22}: {'✅ ДА' if hit_prob >= 0.95 else '❌ НЕТ'}")
    print(f"\n  Симуляций выполнено: {simulator.cache_size}")
    print(f"  {simulator.stats()}")
    print("=" * 60)

    # --- Сохранение результата в JSON ---
    result = {
        "algorithm": "GIDE",
        "best_kpi": final_kpi,
        "hit_probability": round(hit_prob, 4),
        "total_drones": best_idea.total_drones,
        "params": best_idea.to_dict(),
        "simulations_used": simulator.cache_size,
        "convergence_curve": gide.get_convergence_curve(),
    }

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "gide_result.json"
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[RUN] Результат сохранён: {output_path}")

    # --- Визуализация (опционально) ---
    try:
        import matplotlib
        matplotlib.use("Agg")  # без GUI
        from drone_problem.visualize import plot_static_trajectories
        plot_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "best_trajectory.png"
        )
        plot_static_trajectories(
            best_idea, base_simulator,
            title=f"Лучшая тактика | Дронов: {best_idea.total_drones} | P={hit_prob:.2f}",
            save_path=plot_path,
            show=False,
        )
        print(f"[RUN] График траекторий: {plot_path}")
    except Exception as e:
        print(f"[RUN] Визуализация недоступна: {e}")

    return best_idea


if __name__ == "__main__":
    main()
