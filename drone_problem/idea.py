"""A tactic idea for the drone-swarm problem (a parameter dictionary)."""

from __future__ import annotations

import copy
from typing import Any, Dict

from gide.interfaces import Idea


class DroneIdea(Idea):
    """Tactic parameters, as defined by ``drone_problem.config.PARAM_RANGES``.

    Attributes:
        params: Mapping of parameter name to value.
    """

    def __init__(self, params: Dict[str, Any]) -> None:
        self.params: Dict[str, Any] = params

    def clone(self) -> "DroneIdea":
        """Return a deep copy of this tactic."""
        return DroneIdea(copy.deepcopy(self.params))

    def to_dict(self) -> Dict[str, Any]:
        """Return a deep copy of the parameter dictionary."""
        return copy.deepcopy(self.params)

    @property
    def total_drones(self) -> int:
        """Total deployed drones (scouts + attackers); the cost driver."""
        return int(self.params.get("num_scout_drones", 0)) + int(
            self.params.get("attack_drones", 0)
        )

    @property
    def attacker_count(self) -> int:
        """Number of warhead-carrying drones (only they can hit)."""
        return int(self.params.get("attack_drones", 0))

    @property
    def scout_count(self) -> int:
        """Number of scout (jamming/recon) drones."""
        return int(self.params.get("num_scout_drones", 0))

    def __repr__(self) -> str:
        lines = ["DroneIdea("]
        for key, value in self.params.items():
            lines.append(f"  {key}={value!r},")
        lines.append(")")
        return "\n".join(lines)
