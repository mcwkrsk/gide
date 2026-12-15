"""Configuration of the drone-swarm problem.

``PARAM_RANGES`` defines the tactic search space.  Entry formats:

* ``(min, max)`` tuple of two ints    -- integer parameter;
* ``(min, max)`` tuple of two floats  -- continuous parameter;
* list of values                      -- categorical parameter.

``SIM_CONFIG`` defines the air-defence simulator.  Every tactic parameter
must have a causal effect in the simulator; unused parameters would turn
the search into noise fitting (see docs/ARCHITECTURE.md).
"""

from typing import Any

PARAM_RANGES: dict[str, Any] = {
    # Scout group (recon/electronic-warfare drones, carry no warhead).
    "num_scout_drones": (1, 4),
    "scout_formation": ["line", "wedge", "random"],
    # Attacker group (only attackers can destroy the target).
    "attack_drones": (2, 8),
    "attack_pattern": ["frontal", "flank", "pincer", "swarm"],
    # Flight parameters.
    "altitude": (30.0, 100.0),       # flight altitude (m)
    "approach_speed": (10.0, 30.0),  # approach speed (m/s)
    "evasion_maneuver": ["none", "zigzag", "barrel"],
    # Countermeasures.
    "use_decoy": [False, True],
}

SIM_CONFIG: dict[str, Any] = {
    # Field geometry.
    "START_RADIUS": 200.0,        # nominal start radius from the target (m)
    "TARGET_HIT_RADIUS": 5.0,     # terminal radius around the target (m)
    "SIMULATION_STEPS": 500,      # maximum simulation steps
    "DT": 0.1,                    # time step (s)
    # Air defence.
    "DETECTION_RADIUS": 80.0,     # engagement zone radius (m)
    "BASE_INTERCEPT_PROB": 0.12,  # intercept probability per engagement
    # Air defence is sectorised into four quadrants; each sector can run
    # this many simultaneous engagements per step.  AD_CHANNELS is kept
    # as a legacy fallback for older configuration files.
    "AD_CHANNELS_PER_SECTOR": 2,
    "AD_CHANNELS": 3,
    # Finite interceptor inventory per run: every engagement (including
    # shots wasted on decoys) consumes one interceptor.
    "INTERCEPTOR_STOCK": 80,
    # Wind, redrawn per run: magnitude up to WIND_MAX_SPEED (m/s) from a
    # random direction.  It shifts closing speeds, bends recorded paths,
    # and reduces terminal accuracy.
    "WIND_MAX_SPEED": 3.0,
    "WIND_TERMINAL_PENALTY": 0.02,   # per (m/s) of wind magnitude
    "WIND_DRIFT_FACTOR": 0.5,        # homing correction factor for paths
    # Moving target, redrawn per run: velocity magnitude up to
    # TARGET_SPEED_MAX (m/s) from a random direction.
    "TARGET_SPEED_MAX": 2.0,
    "TARGET_TERMINAL_PENALTY": 0.03,  # per (m/s) of target speed
    # Static modifiers of the per-engagement intercept probability.
    # Altitude matters only through these bands: values inside a band are
    # equivalent for the simulator (and share cache entries).
    "ALTITUDE_BANDS": {
        "low": (30.0, 50.0),
        "mid": (50.0, 70.0),
        "high": (70.0, 100.0),
    },
    "ALTITUDE_MODIFIERS": {"low": 0.6, "mid": 1.0, "high": 1.4},
    "EVASION_MODIFIERS": {"none": 1.0, "zigzag": 0.7, "barrel": 0.5},
    # Scouts jam the air defence while alive inside the detection zone:
    # each surviving scout multiplies the intercept probability.
    "SCOUT_JAM_PER_SCOUT": 0.85,
    "SCOUT_JAM_MIN_FACTOR": 0.40,
    # Decoys are phantom tracks that soak up engagement channels.
    "DECOY_COUNT": 2,
    # Terminal accuracy trade-off: approaching faster than the threshold
    # reduces the probability that reaching the target destroys it.
    "TERMINAL_SPEED_THRESHOLD": 22.0,
    "TERMINAL_PENALTY_PER_MPS": 0.02,
    "TERMINAL_MIN_PROB": 0.50,
    # Altitude trade-off at the terminal phase: the low band is hardest
    # to intercept but terrain/turbulence degrades terminal accuracy.
    "TERMINAL_ALTITUDE_FACTORS": {"low": 0.90, "mid": 1.0, "high": 1.0},
    # Estimation and fitness encoding.
    "NUM_MONTE_CARLO_RUNS": 200,
    "SUCCESS_THRESHOLD": 0.95,
    # Ranking treats probabilities within this margin below the threshold
    # as not yet feasible, which protects the selection from Monte Carlo
    # noise at the boundary (winner's curse).  The reported feasibility
    # flag still uses SUCCESS_THRESHOLD itself.
    "FITNESS_SAFETY_MARGIN": 0.02,
    # Infeasible ideas score PENALTY + deficit_weight * (threshold - p)
    # + cost_weight * drones, so the fitness always carries a gradient
    # towards feasibility (unlike a flat penalty).
    "PENALTY": 1000.0,
    "FITNESS_DEFICIT_WEIGHT": 100.0,
    "FITNESS_COST_WEIGHT": 0.01,
    "FITNESS_MARGIN_WEIGHT": 0.1,
}

# Backwards-compatible alias for the altitude band table.
SIM_CONFIG["ALTITUDE_FACTOR"] = SIM_CONFIG["ALTITUDE_BANDS"]
