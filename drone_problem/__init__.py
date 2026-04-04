"""
Задача оптимизации тактики роя дронов.
"""
from .idea import DroneIdea
from .generator import DroneIdeaGenerator
from .simulator import DroneSimulator
from .config import PARAM_RANGES, SIM_CONFIG

__all__ = ["DroneIdea", "DroneIdeaGenerator", "DroneSimulator", "PARAM_RANGES", "SIM_CONFIG"]
