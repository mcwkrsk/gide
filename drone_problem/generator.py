"""Random tactic generator: initial sampling, local steps, mutation, crossover.

All randomness flows through an injected ``random.Random`` instance, so
runs are reproducible without touching global random state.  Local steps
always change at least one parameter value (steps at a range boundary
point inward instead of clipping to the current value).
"""

from __future__ import annotations

import random
from typing import Any, cast

from gide.interfaces import Idea, IdeaGenerator

from .config import PARAM_RANGES
from .idea import DroneIdea


class DroneIdeaGenerator(IdeaGenerator):
    """Generates tactics over a mixed integer/continuous/categorical space.

    Args:
        param_ranges: Search-space specification (see ``config.py``).
        improvement_step_fraction: Local step size as a fraction of each
            continuous parameter range.
        multi_param_probability: Probability that an improvement changes
            a second parameter as well.
        rng: Randomness source; inject a seeded ``random.Random`` for
            reproducible experiments.
    """

    def __init__(
        self,
        param_ranges: dict[str, Any] | None = None,
        improvement_step_fraction: float = 0.08,
        multi_param_probability: float = 0.15,
        rng: random.Random | None = None,
    ) -> None:
        self.param_ranges: dict[str, Any] = param_ranges or PARAM_RANGES
        self.improvement_step_fraction = improvement_step_fraction
        self.multi_param_probability = multi_param_probability
        self._rng = rng if rng is not None else random.Random()

        self._param_types: dict[str, str] = {}
        for name, spec in self.param_ranges.items():
            if isinstance(spec, list):
                self._param_types[name] = "categorical"
            elif isinstance(spec[0], int) and isinstance(spec[1], int):
                self._param_types[name] = "integer"
            else:
                self._param_types[name] = "continuous"
        self._coord_cursor = 0
        self._direction = 1

    # -- IdeaGenerator interface -------------------------------------------

    def generate_initial(self) -> DroneIdea:
        """Sample a tactic uniformly from the whole parameter space."""
        return DroneIdea({name: self._sample_random(name) for name in self.param_ranges})

    def generate_improvement(self, parent: Idea) -> DroneIdea:
        """Change one parameter by a small step (a second one sometimes)."""
        drone_parent = cast(DroneIdea, parent)
        child = drone_parent.clone()
        names = list(self.param_ranges.keys())
        first = self._rng.choice(names)
        child.params[first] = self._small_step(first, drone_parent.params[first])
        if self._rng.random() < self.multi_param_probability and len(names) > 1:
            second = self._rng.choice([n for n in names if n != first])
            child.params[second] = self._small_step(second, drone_parent.params[second])
        return child

    def generate_random_mutation(self, parent: Idea) -> DroneIdea:
        """Strong perturbation: full resample or one maximal change."""
        if self._rng.random() < 0.5:
            return self.generate_initial()
        drone_parent = cast(DroneIdea, parent)
        child = drone_parent.clone()
        name = self._rng.choice(list(self.param_ranges.keys()))
        # Resample until the value actually changes (bounded attempts).
        for _ in range(10):
            value = self._sample_random(name)
            if value != drone_parent.params[name]:
                break
        child.params[name] = value
        return child

    def structured_improvements(self, parent: Idea, count: int) -> list[Idea]:
        """Produce ``count`` systematic single-parameter neighbours.

        A rotating cursor visits parameters in order and alternates the
        step direction across calls, so every coordinate and direction is
        covered evenly without wasting evaluations on repeated random
        choices.  Steps at a range boundary point inward.
        """
        drone_parent = cast(DroneIdea, parent)
        names = list(self.param_ranges.keys())
        children: list[Idea] = []
        for i in range(count):
            name = names[(self._coord_cursor + i) % len(names)]
            direction = self._direction if ((self._coord_cursor + i) // len(names)) % 2 == 0 else -self._direction
            child = drone_parent.clone()
            child.params[name] = self._step_in_direction(name, drone_parent.params[name], direction)
            children.append(child)
        self._coord_cursor = (self._coord_cursor + count) % len(names)
        self._direction *= -1
        return children

    def _step_in_direction(self, param_name: str, current_value: Any, direction: int) -> Any:
        """Step one parameter in ``direction`` (+1/-1), respecting bounds."""
        spec = self.param_ranges[param_name]
        ptype = self._param_types[param_name]

        if ptype == "categorical":
            if len(spec) == 1:
                return current_value
            idx = spec.index(current_value)
            return spec[(idx + direction) % len(spec)]

        lo, hi = spec
        if ptype == "integer":
            if current_value <= lo:
                direction = 1
            elif current_value >= hi:
                direction = -1
            return max(lo, min(hi, int(current_value) + direction))

        step = (hi - lo) * self.improvement_step_fraction
        if current_value <= lo:
            direction = 1
        elif current_value >= hi:
            direction = -1
        return round(max(lo, min(hi, float(current_value) + direction * step)), 2)

    def idea_from_dict(self, data: dict[str, Any]) -> DroneIdea:
        """Rebuild a tactic from its ``to_dict`` representation."""
        return DroneIdea(dict(data))

    def crossover(self, parent_a: Idea, parent_b: Idea) -> DroneIdea:
        """Uniform crossover: each parameter taken from either parent."""
        a, b = cast(DroneIdea, parent_a), cast(DroneIdea, parent_b)
        params = {
            name: (a.params[name] if self._rng.random() < 0.5 else b.params[name])
            for name in self.param_ranges
        }
        return DroneIdea(params)

    # -- Sampling helpers ----------------------------------------------------

    def _sample_random(self, param_name: str) -> Any:
        spec = self.param_ranges[param_name]
        ptype = self._param_types[param_name]
        if ptype == "categorical":
            return self._rng.choice(spec)
        lo, hi = spec
        if ptype == "integer":
            return self._rng.randint(lo, hi)
        return round(self._rng.uniform(lo, hi), 2)

    def _small_step(self, param_name: str, current_value: Any) -> Any:
        spec = self.param_ranges[param_name]
        ptype = self._param_types[param_name]

        if ptype == "categorical":
            if len(spec) == 1:
                return current_value
            idx = spec.index(current_value)
            delta = self._rng.choice([-1, 1])
            return spec[(idx + delta) % len(spec)]

        lo, hi = spec
        if ptype == "integer":
            if current_value <= lo:
                delta = 1
            elif current_value >= hi:
                delta = -1
            else:
                delta = self._rng.choice([-1, 1])
            return max(lo, min(hi, current_value + delta))

        # Continuous: at a boundary, always step inward.
        step = (hi - lo) * self._rng.uniform(
            self.improvement_step_fraction * 0.5,
            self.improvement_step_fraction * 1.5,
        )
        if current_value <= lo:
            delta = step
        elif current_value >= hi:
            delta = -step
        else:
            delta = self._rng.choice([-1, 1]) * step
        return round(max(lo, min(hi, current_value + delta)), 2)
