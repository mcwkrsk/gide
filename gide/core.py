"""
Ядро алгоритма GIDE (Greedy Idea Deepening Evolution).

Алгоритм работает в три фазы:
1. Генерация начальных идей и их оценка.
2. Жадное углубление лучших идей (рекурсивное улучшение).
3. Возврат глобально лучшей найденной идеи.
"""
import random
from typing import List, Optional, Tuple

from .interfaces import Idea, IdeaGenerator, Simulator
from .utils import is_better, sort_ideas


class GIDE:
    """
    Greedy Idea Deepening Evolution — алгоритм оптимизации.
    
    Сочетает:
    - Широкий начальный поиск (много случайных идей)
    - Жадное локальное углубление (итеративное улучшение лучшей)
    - Мутации (случайные скачки для выхода из локальных оптимумов)
    - Перебор по рейтингу (если углубление зашло в тупик — следующая идея)
    
    Args:
        generator: Генератор идей и улучшений.
        simulator: Симулятор для оценки KPI.
        num_initial_ideas: Количество начальных случайных идей.
        max_deepening_depth: Максимальная глубина рекурсивного углубления.
        mutation_probability: Вероятность добавить мутацию вместо улучшения.
        num_children_per_step: Количество потомков на каждом шаге углубления.
        maximize_kpi: Если True — максимизируем KPI, иначе — минимизируем.
        verbose: Если True — выводим лог прогресса.
    """

    def __init__(
        self,
        generator: IdeaGenerator,
        simulator: Simulator,
        num_initial_ideas: int = 8,
        max_deepening_depth: int = 5,
        mutation_probability: float = 0.2,
        num_children_per_step: int = 5,
        maximize_kpi: bool = False,
        verbose: bool = True,
    ) -> None:
        self.generator = generator
        self.simulator = simulator
        self.num_initial_ideas = num_initial_ideas
        self.max_deepening_depth = max_deepening_depth
        self.mutation_probability = mutation_probability
        self.num_children_per_step = num_children_per_step
        self.maximize_kpi = maximize_kpi
        self.verbose = verbose

        # История всех оценённых идей (для анализа сходимости)
        self.evaluation_history: List[float] = []
        self._best_so_far: Optional[float] = None

    # ------------------------------------------------------------------
    # Публичный API
    # ------------------------------------------------------------------

    def run(self) -> Idea:
        """
        Запускает алгоритм GIDE и возвращает лучшую найденную идею.
        
        Returns:
            Идея с наилучшим KPI.
        """
        # Фаза 1: Генерация и оценка начальных идей
        if self.verbose:
            print(f"\n[GIDE] Генерация {self.num_initial_ideas} начальных идей...")

        initial_ideas = [
            self.generator.generate_initial()
            for _ in range(self.num_initial_ideas)
        ]
        ranked = self._evaluate_and_rank(initial_ideas)

        kpis = [round(kpi, 2) for _, kpi in ranked]
        if self.verbose:
            print(f"[GIDE] Начальные KPI: {kpis}")

        # Обновляем лучший найденный результат
        self._update_best(ranked[0][1])

        # Фаза 2: Углубление по рейтингу
        global_best_idea, global_best_kpi = ranked[0]

        for rank, (idea, kpi) in enumerate(ranked):
            if self.verbose:
                print(f"\n[GIDE] Углубление идеи #{rank + 1} (KPI={kpi:.2f})...")

            deepened_idea, deepened_kpi = self._deepen(idea, kpi, depth=0)

            if is_better(deepened_kpi, global_best_kpi, self.maximize_kpi):
                global_best_idea = deepened_idea
                global_best_kpi = deepened_kpi
                if self.verbose:
                    print(f"[GIDE] 🏆 Новый глобальный лучший: KPI={global_best_kpi:.2f}")

        if self.verbose:
            print(f"\n[GIDE] ✅ Завершено. Лучший KPI: {global_best_kpi:.2f}")

        return global_best_idea

    # ------------------------------------------------------------------
    # Внутренние методы
    # ------------------------------------------------------------------

    def _deepen(
        self,
        seed: Idea,
        seed_kpi: float,
        depth: int,
    ) -> Tuple[Idea, float]:
        """
        Рекурсивно углубляет идею, порождая и оценивая потомков.
        
        Если хотя бы один потомок лучше родителя — углубляемся дальше.
        Иначе — возвращаем лучшее найденное.
        
        Args:
            seed: Текущая лучшая идея (родитель).
            seed_kpi: KPI родителя.
            depth: Текущая глубина рекурсии.
            
        Returns:
            Пара (лучшая_идея, лучший_KPI).
        """
        if depth >= self.max_deepening_depth:
            return seed, seed_kpi

        # Генерируем потомков: улучшения + иногда мутации
        children = self._generate_children(seed)
        ranked_children = self._evaluate_and_rank(children)

        best_child, best_child_kpi = ranked_children[0]

        if is_better(best_child_kpi, seed_kpi, self.maximize_kpi):
            if self.verbose:
                print(
                    f"  [Depth {depth + 1}] Улучшение: "
                    f"{seed_kpi:.2f} → {best_child_kpi:.2f}"
                )
            self._update_best(best_child_kpi)
            # Рекурсивно углубляем лучшего потомка
            return self._deepen(best_child, best_child_kpi, depth + 1)
        else:
            if self.verbose:
                print(f"  [Depth {depth + 1}] Нет улучшения. Стоп.")
            return seed, seed_kpi

    def _generate_children(self, parent: Idea) -> List[Idea]:
        """
        Генерирует список потомков для текущей идеи.
        
        Большинство потомков — локальные улучшения.
        С вероятностью mutation_probability добавляется мутация.
        
        Args:
            parent: Родительская идея.
            
        Returns:
            Список потомков.
        """
        children: List[Idea] = []
        for _ in range(self.num_children_per_step):
            if random.random() < self.mutation_probability:
                children.append(self.generator.generate_random_mutation(parent))
            else:
                children.append(self.generator.generate_improvement(parent))
        return children

    def _evaluate_and_rank(
        self, ideas: List[Idea]
    ) -> List[Tuple[Idea, float]]:
        """
        Оценивает все идеи и возвращает отсортированный список.
        
        Args:
            ideas: Список идей для оценки.
            
        Returns:
            Список пар (идея, KPI), отсортированный от лучшего к худшему.
        """
        scored = [(idea, self.simulator.evaluate(idea)) for idea in ideas]
        # Записываем в историю
        for _, kpi in scored:
            self.evaluation_history.append(kpi)
        return sort_ideas(scored, self.maximize_kpi)

    def _update_best(self, kpi: float) -> None:
        """Обновляет текущий лучший KPI в истории."""
        if self._best_so_far is None or is_better(kpi, self._best_so_far, self.maximize_kpi):
            self._best_so_far = kpi

    def get_convergence_curve(self) -> List[float]:
        """
        Возвращает кривую сходимости: лучший KPI после каждой симуляции.
        
        Returns:
            Список лучших KPI по мере накопления симуляций.
        """
        curve: List[float] = []
        current_best: Optional[float] = None
        for kpi in self.evaluation_history:
            if current_best is None or is_better(kpi, current_best, self.maximize_kpi):
                current_best = kpi
            curve.append(current_best)
        return curve
