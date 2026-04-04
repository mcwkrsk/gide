"""
Сравнение методов оптимизации: GIDE vs Случайный поиск vs Генетический алгоритм.
Строит график сходимости при одинаковом бюджете симуляций.

Запуск:
    python experiments/compare_methods.py
"""
import os
import sys
import random
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gide import GIDE, CachingSimulator
from gide.utils import is_better, sort_ideas
from drone_problem import DroneIdeaGenerator, DroneSimulator
from drone_problem.idea import DroneIdea

BUDGET = 500       # Бюджет симуляций для каждого метода
N_RUNS = 3         # Количество независимых запусков для усреднения
SEED_BASE = 42

# ---------------------------------------------------------------------------
# Вспомогательные алгоритмы
# ---------------------------------------------------------------------------

def random_search(generator, simulator, budget: int) -> List[float]:
    """Случайный поиск: генерируем идеи одну за другой."""
    curve: List[float] = []
    best = float("inf")
    for _ in range(budget):
        idea = generator.generate_initial()
        kpi = simulator.evaluate(idea)
        best = min(best, kpi)
        curve.append(best)
    return curve


def genetic_algorithm(
    generator, simulator, budget: int,
    pop_size: int = 20, mutation_rate: float = 0.3,
) -> List[float]:
    """
    Простой генетический алгоритм с турнирной селекцией и мутациями.
    """
    from drone_problem.idea import DroneIdea

    curve: List[float] = []
    best = float("inf")
    evaluations = 0

    # Начальная популяция
    population = []
    for _ in range(min(pop_size, budget)):
        idea = generator.generate_initial()
        kpi = simulator.evaluate(idea)
        evaluations += 1
        population.append((idea, kpi))
        best = min(best, kpi)
        curve.append(best)

    # Эволюционные итерации
    while evaluations < budget:
        # Сортируем по KPI
        population = sort_ideas(population, maximize=False)
        new_pop = population[:pop_size // 2]  # элита

        # Генерируем потомков
        while len(new_pop) < pop_size and evaluations < budget:
            # Турнирная селекция
            candidates = random.choices(population, k=3)
            parent = min(candidates, key=lambda x: x[1])[0]

            # Мутация или улучшение
            if random.random() < mutation_rate:
                child = generator.generate_random_mutation(parent)
            else:
                child = generator.generate_improvement(parent)

            kpi = simulator.evaluate(child)
            evaluations += 1
            new_pop.append((child, kpi))
            best = min(best, kpi)
            curve.append(best)

        population = new_pop

    return curve[:budget]


def run_gide(generator, simulator, budget_hint: int) -> Tuple[List[float], int]:
    """Запускает GIDE и возвращает кривую сходимости."""
    gide = GIDE(
        generator=generator,
        simulator=simulator,
        num_initial_ideas=8,
        max_deepening_depth=5,
        mutation_probability=0.2,
        num_children_per_step=5,
        maximize_kpi=False,
        verbose=False,
    )
    gide.run()
    return gide.get_convergence_curve()


# ---------------------------------------------------------------------------
# Основная функция сравнения
# ---------------------------------------------------------------------------

def run_comparison():
    print("=" * 60)
    print(" Сравнение методов оптимизации")
    print(f" Бюджет симуляций: {BUDGET} | Запусков: {N_RUNS}")
    print("=" * 60)

    results = {
        "GIDE": [],
        "Random Search": [],
        "Genetic Algorithm": [],
    }

    for run_idx in range(N_RUNS):
        seed = SEED_BASE + run_idx * 17
        random.seed(seed)
        np.random.seed(seed)
        print(f"\n[Run {run_idx + 1}/{N_RUNS}]")

        # Каждый метод использует свой независимый кеш
        base_sim = DroneSimulator(seed=seed)

        # --- GIDE ---
        gen = DroneIdeaGenerator()
        cached = CachingSimulator(base_sim)
        curve = run_gide(gen, cached, BUDGET)
        # Дополняем до BUDGET финальным значением
        last = curve[-1] if curve else float("inf")
        curve += [last] * max(0, BUDGET - len(curve))
        results["GIDE"].append(curve[:BUDGET])
        print(f"  GIDE:       лучший KPI = {curve[-1]:.1f}, симуляций = {len(curve)}")

        # --- Random Search ---
        random.seed(seed)
        np.random.seed(seed)
        gen2 = DroneIdeaGenerator()
        cached2 = CachingSimulator(DroneSimulator(seed=seed))
        curve2 = random_search(gen2, cached2, BUDGET)
        results["Random Search"].append(curve2)
        print(f"  Random:     лучший KPI = {curve2[-1]:.1f}")

        # --- GA ---
        random.seed(seed)
        np.random.seed(seed)
        gen3 = DroneIdeaGenerator()
        cached3 = CachingSimulator(DroneSimulator(seed=seed))
        curve3 = genetic_algorithm(gen3, cached3, BUDGET)
        results["Genetic Algorithm"].append(curve3)
        print(f"  GA:         лучший KPI = {curve3[-1]:.1f}")

    # --- Усредняем результаты ---
    avg_results = {}
    for method, curves in results.items():
        arr = np.array([c[:BUDGET] for c in curves])
        avg_results[method] = arr.mean(axis=0)

    # --- Итоговая таблица ---
    print("\n" + "=" * 60)
    print(" Итоговые результаты (среднее по запускам)")
    print("=" * 60)
    for method, curve in avg_results.items():
        print(f"  {method:<22}: {curve[-1]:.2f}")

    # --- График сходимости ---
    _plot_convergence(avg_results)

    return avg_results


def _plot_convergence(results: dict) -> None:
    """Строит и сохраняет график сходимости."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")

        colors = {"GIDE": "#44ff88", "Random Search": "#ff6644", "Genetic Algorithm": "#4488ff"}
        styles = {"GIDE": "-", "Random Search": "--", "Genetic Algorithm": "-."}
        widths = {"GIDE": 2.5, "Random Search": 1.8, "Genetic Algorithm": 1.8}

        x = np.arange(1, BUDGET + 1)
        for method, curve in results.items():
            ax.plot(x, curve, label=method,
                    color=colors[method],
                    linestyle=styles[method],
                    linewidth=widths[method],
                    alpha=0.9)

        # Порог штрафа
        ax.axhline(y=1000, color="#ff4444", alpha=0.3, linestyle=":",
                   label="Штраф (порог P<0.95)")

        ax.set_xlabel("Количество симуляций", color="#aaaaaa", fontsize=11)
        ax.set_ylabel("Лучший KPI (дронов)", color="#aaaaaa", fontsize=11)
        ax.set_title(
            "Сходимость алгоритмов оптимизации тактики роя дронов",
            color="white", fontsize=13, pad=12
        )
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

        legend = ax.legend(
            facecolor="#1a1a2e", edgecolor="#444444",
            labelcolor="white", fontsize=10
        )
        ax.set_xlim(1, BUDGET)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.15, color="#ffffff")

        output = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "convergence_comparison.png"
        )
        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"\n[compare] График сохранён: {output}")
        plt.close()
    except Exception as e:
        print(f"[compare] График недоступен: {e}")


if __name__ == "__main__":
    run_comparison()
