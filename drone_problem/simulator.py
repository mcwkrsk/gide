"""Monte Carlo air-defence simulator for drone-swarm tactics.

Model (2D field, target at the origin):

* Every drone starts on a circle around the target and flies straight at
  it.  Start angles/radii follow the tactic: ``scout_formation`` arranges
  the scouts, ``attack_pattern`` arranges wave timing and approach axes
  of the attackers (see :meth:`DroneSimulator._start_layout`).
* Only attackers carry a warhead.  Scouts jam the air defence: while a
  scout is alive inside the detection zone it multiplies the intercept
  probability by ``SCOUT_JAM_PER_SCOUT`` (bounded below).
* The air defence has ``AD_CHANNELS`` simultaneous engagement channels
  per step.  It picks targets uniformly among the drones in the zone,
  plus ``DECOY_COUNT`` phantom tracks when decoys are used, so decoys and
  saturated (simultaneous) arrivals dilute its fire.  A targeted drone is
  destroyed with probability ``base * altitude_mod * evasion_mod * jam``.
* Reaching the target is not automatic victory: terminal accuracy drops
  when the approach speed exceeds ``TERMINAL_SPEED_THRESHOLD``.  A miss
  expends the attacker; the run continues with the remaining drones.

Scoring: a tactic costs ``total_drones`` and is feasible when the Monte
Carlo hit probability reaches ``SUCCESS_THRESHOLD``.  The scalar fitness
keeps a gradient everywhere (see :meth:`fitness_from_probability`).

Reproducibility: the random stream of every evaluation is derived from
the simulator seed and the idea's *effective* signature, so results do
not depend on evaluation order and are reproducible in parallel workers.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from gide.interfaces import EvaluationResult, Simulator

from .config import SIM_CONFIG
from .idea import DroneIdea


class DroneSimulator(Simulator):
    """Scores tactics by Monte Carlo simulation.

    Args:
        config: Simulator configuration (defaults to ``SIM_CONFIG``).
            The mapping is copied; nested tables are treated as read-only.
        seed: Base seed for the order-independent per-evaluation streams.
    """

    def __init__(self, config: Optional[Dict] = None, seed: int = 42) -> None:
        self.cfg: Dict = dict(config) if config is not None else dict(SIM_CONFIG)
        self.seed = int(seed)
        self._evasion_mods: Dict[str, float] = self.cfg["EVASION_MODIFIERS"]
        self._altitude_mods: Dict[str, float] = self.cfg["ALTITUDE_MODIFIERS"]
        fingerprint_payload = json.dumps(self.cfg, sort_keys=True, default=str)
        self._config_fingerprint = hashlib.sha256(fingerprint_payload.encode()).hexdigest()

    # -- Introspection used by CachingSimulator -----------------------------

    @property
    def config_fingerprint(self) -> str:
        """Hash of the full configuration; part of every cache key."""
        return self._config_fingerprint

    @property
    def params(self) -> Dict:
        """Legacy alias for the configuration mapping."""
        return self.cfg

    def effective_signature(self, idea: DroneIdea) -> Dict:
        """Simulator-relevant reduction of a tactic.

        Altitude influences the simulation only through its band, so the
        exact value inside a band is collapsed.  Two tactics with the
        same signature are the same simulation.
        """
        signature = idea.to_dict()
        if "altitude" in signature:
            signature["altitude"] = self._get_altitude_band(float(signature["altitude"]))
        return signature

    # -- Simulator interface --------------------------------------------------

    def evaluate(self, idea: DroneIdea) -> float:
        """Return the scalar fitness (see :meth:`fitness_from_probability`)."""
        return self.evaluate_detailed(idea).fitness

    def evaluate_detailed(self, idea: DroneIdea) -> EvaluationResult:
        """Estimate the hit probability and encode the scalar fitness."""
        n_runs = int(self.cfg["NUM_MONTE_CARLO_RUNS"])
        hit_probability = self.compute_hit_probability(idea, n_runs=n_runs)
        total = idea.total_drones
        feasible = hit_probability >= float(self.cfg["SUCCESS_THRESHOLD"])
        return EvaluationResult(
            fitness=self.fitness_from_probability(hit_probability, total, cfg=self.cfg),
            feasible=feasible,
            metrics={
                "hit_probability": hit_probability,
                "total_drones": total,
                "attacker_count": idea.attacker_count,
                "scout_count": idea.scout_count,
                "monte_carlo_runs": n_runs,
                "base_intercept_probability": self._base_intercept_prob(idea),
            },
        )

    @staticmethod
    def fitness_from_probability(hit_probability: float, total_drones: int, cfg: Optional[Dict] = None) -> float:
        """Encode (feasibility, cost, margin) into one minimisation scalar.

        Feasible ideas always rank below infeasible ones.  Among feasible
        ideas fewer drones win, and at equal drone count a larger safety
        margin above the threshold wins -- so moves that only increase
        the margin are accepted and can be followed by cost reductions.
        Among infeasible ideas the deficit below the threshold dominates,
        then drone count.

        The ranking threshold is ``SUCCESS_THRESHOLD`` plus
        ``FITNESS_SAFETY_MARGIN``: ideas whose estimated probability sits
        within Monte Carlo noise of the threshold are still pushed to
        improve, which protects the final selection from the winner's
        curse.  Reported feasibility keeps using the plain threshold.
        """
        cfg = cfg or SIM_CONFIG
        threshold = min(
            0.99,
            float(cfg["SUCCESS_THRESHOLD"]) + float(cfg.get("FITNESS_SAFETY_MARGIN", 0.0)),
        )
        penalty = float(cfg.get("PENALTY", 1000.0))
        if hit_probability >= threshold:
            margin_weight = float(cfg.get("FITNESS_MARGIN_WEIGHT", 0.1))
            return float(total_drones) - (hit_probability - threshold) * margin_weight
        deficit_weight = float(cfg.get("FITNESS_DEFICIT_WEIGHT", 100.0))
        cost_weight = float(cfg.get("FITNESS_COST_WEIGHT", 0.01))
        deficit = threshold - hit_probability
        return penalty + deficit * deficit_weight + float(total_drones) * cost_weight

    # -- Monte Carlo estimation ------------------------------------------------

    def compute_hit_probability(self, idea: DroneIdea, n_runs: Optional[int] = None) -> float:
        """Estimate P(at least one attacker destroys the target)."""
        runs = int(n_runs) if n_runs is not None else int(self.cfg["NUM_MONTE_CARLO_RUNS"])
        rng = self._derive_rng(idea, salt="evaluation")
        intercept_prob = self._base_intercept_prob(idea)
        successes = sum(1 for _ in range(runs) if self._simulate_once(idea, intercept_prob, rng))
        return successes / runs if runs > 0 else 0.0

    def simulate_trajectory(self, idea: DroneIdea) -> Tuple[List[List[np.ndarray]], List[bool]]:
        """Run one illustrative simulation and return trajectories.

        Returns:
            ``(trajectories, survived)`` where ``trajectories[i]`` is the
            list of positions of drone *i* (scouts first, then attackers)
            and ``survived[i]`` tells whether it was still flying when
            the run ended.
        """
        rng = self._derive_rng(idea, salt="trajectory")
        return self._simulate_once(idea, self._base_intercept_prob(idea), rng, record_traj=True)

    def _derive_rng(self, idea: DroneIdea, salt: str = "evaluation") -> np.random.Generator:
        """Create the order-independent random stream for one idea."""
        payload = json.dumps(
            {"seed": self.seed, "salt": salt, "signature": self.effective_signature(idea)},
            sort_keys=True,
            default=str,
        )
        seed_int = int(hashlib.sha256(payload.encode()).hexdigest()[:16], 16)
        return np.random.default_rng(seed_int)

    # -- Intercept model --------------------------------------------------------

    def _base_intercept_prob(self, idea: DroneIdea) -> float:
        """Per-engagement intercept probability before dynamic modifiers.

        Combines the base probability with the altitude-band and evasion
        modifiers.  Scout jamming (dynamic, per-step) and decoy dilution
        (channel selection) are applied inside the simulation loop.
        """
        base = float(self.cfg["BASE_INTERCEPT_PROB"])
        params = idea.params
        alt_mod = self._altitude_mods[self._get_altitude_band(float(params["altitude"]))]
        ev_mod = self._evasion_mods.get(params["evasion_maneuver"], 1.0)
        return base * alt_mod * ev_mod

    def _compute_intercept_prob(self, idea: DroneIdea) -> float:
        """Backward-compatible alias of :meth:`_base_intercept_prob`."""
        return self._base_intercept_prob(idea)

    def _terminal_hit_probability(self, idea: DroneIdea) -> float:
        """Probability that an attacker reaching the target destroys it."""
        speed = float(idea.params["approach_speed"])
        threshold = float(self.cfg["TERMINAL_SPEED_THRESHOLD"])
        penalty = float(self.cfg["TERMINAL_PENALTY_PER_MPS"])
        floor = float(self.cfg["TERMINAL_MIN_PROB"])
        return max(floor, min(1.0, 1.0 - max(0.0, speed - threshold) * penalty))

    def _get_altitude_band(self, altitude: float) -> str:
        """Return the altitude band containing ``altitude`` (default mid)."""
        bands = self.cfg.get("ALTITUDE_BANDS") or self.cfg.get("ALTITUDE_FACTOR", {})
        for band, (lo, hi) in bands.items():
            if lo <= altitude <= hi:
                return band
        return "mid"

    # -- Start layout -------------------------------------------------------------

    def _start_layout(
        self, idea: DroneIdea, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute start positions from formation/pattern choices.

        Returns ``(positions, unit_directions, radii, is_attacker)`` with
        scouts first.  Angles set the approach axes (visible in plots);
        radii set wave timing, which interacts with the limited number
        of air-defence channels.
        """
        params = idea.params
        start_r = float(self.cfg["START_RADIUS"])
        n_scouts = idea.scout_count
        n_attackers = idea.attacker_count

        # --- Scouts -------------------------------------------------------
        scout_angles = np.zeros(n_scouts)
        scout_radii = np.full(n_scouts, start_r)
        formation = params.get("scout_formation", "line")
        if n_scouts:
            base_angle = 2.0
            if formation == "wedge":
                # Leader closest to the target, followers trailing behind.
                scout_radii = start_r + np.arange(n_scouts) * 12.0
                signs = np.where(np.arange(n_scouts) % 2 == 0, 1.0, -1.0)
                scout_angles = base_angle + signs * (np.arange(n_scouts) // 2 + 1) * 0.08
                scout_angles[0] = base_angle
            elif formation == "random":
                scout_angles = rng.uniform(0.0, 2.0 * np.pi, n_scouts)
                scout_radii = start_r + rng.uniform(-15.0, 15.0, n_scouts)
            else:  # "line" (and fallback): simultaneous arc.
                offsets = (np.arange(n_scouts) - (n_scouts - 1) / 2.0) * 0.14
                scout_angles = base_angle + offsets

        # --- Attackers -------------------------------------------------------
        attacker_angles = np.zeros(n_attackers)
        attacker_radii = np.full(n_attackers, start_r)
        pattern = params.get("attack_pattern", "frontal")
        if n_attackers:
            if pattern == "flank":
                # Early fixing wave (40%, closer) plus a later main wave.
                n_first = max(1, int(round(0.4 * n_attackers)))
                for i in range(n_attackers):
                    if i < n_first:
                        attacker_angles[i] = 1.1 + rng.uniform(-0.06, 0.06)
                        attacker_radii[i] = start_r - 30.0
                    else:
                        attacker_angles[i] = 1.1 + rng.uniform(-0.16, 0.16)
                        attacker_radii[i] = start_r + 20.0
            elif pattern == "pincer":
                # Two simultaneous axes; the second wave is slightly delayed.
                for i in range(n_attackers):
                    if i % 2 == 0:
                        attacker_angles[i] = rng.uniform(-0.05, 0.05)
                        attacker_radii[i] = start_r
                    else:
                        attacker_angles[i] = np.pi + rng.uniform(-0.05, 0.05)
                        attacker_radii[i] = start_r + 10.0
            elif pattern == "swarm":
                # Evenly spread axes in four staggered waves.
                for i in range(n_attackers):
                    attacker_angles[i] = 2.0 * np.pi * i / n_attackers + rng.uniform(-0.04, 0.04)
                    attacker_radii[i] = start_r + (i % 4) * 12.0
            else:  # "frontal" (and fallback): one simultaneous wave on one axis.
                attacker_angles = rng.uniform(-0.04, 0.04, n_attackers)
                attacker_radii = np.full(n_attackers, start_r)

        angles = np.concatenate([scout_angles, attacker_angles])
        radii = np.concatenate([scout_radii, attacker_radii])
        if len(radii):
            radii = radii + rng.uniform(-2.0, 2.0, len(radii))
        is_attacker = np.zeros(len(radii), dtype=bool)
        if n_attackers:
            is_attacker[n_scouts:] = True
        positions = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        directions = np.column_stack([np.cos(angles), np.sin(angles)])
        return positions, directions, radii, is_attacker

    # -- One Monte Carlo run -------------------------------------------------------

    def _simulate_once(
        self,
        idea: DroneIdea,
        intercept_prob: float,
        rng: np.random.Generator,
        record_traj: bool = False,
    ):
        """Run a single engagement.

        Returns ``True`` when an attacker destroys the target.  With
        ``record_traj=True`` returns ``(trajectories, alive_flags)``.
        """
        params = idea.params
        speed = float(params["approach_speed"])
        dt = float(self.cfg["DT"])
        step_len = speed * dt
        target_r = float(self.cfg["TARGET_HIT_RADIUS"])
        detect_r = float(self.cfg["DETECTION_RADIUS"])
        max_steps = int(self.cfg["SIMULATION_STEPS"])
        channels = int(self.cfg.get("AD_CHANNELS", 3))
        decoy_count = int(self.cfg.get("DECOY_COUNT", 0)) if params.get("use_decoy") else 0
        jam_per_scout = float(self.cfg.get("SCOUT_JAM_PER_SCOUT", 1.0))
        jam_min = float(self.cfg.get("SCOUT_JAM_MIN_FACTOR", 0.0))
        terminal_prob = self._terminal_hit_probability(idea)

        positions, directions, distances, is_attacker = self._start_layout(idea, rng)
        distances = distances.astype(float).copy()
        num_drones = len(distances)
        alive = np.ones(num_drones, dtype=bool)

        trajectories: List[List[np.ndarray]] = [[] for _ in range(num_drones)]
        if record_traj:
            for i in range(num_drones):
                trajectories[i].append(positions[i].copy())

        def finish(success: bool):
            if record_traj:
                return trajectories, alive.tolist()
            return success

        if num_drones == 0 or not is_attacker.any():
            return finish(False)

        for _ in range(max_steps):
            if not alive[is_attacker].any():
                break

            # Move every live drone straight towards the target.  Each
            # drone keeps its initial heading ray, so its distance to the
            # target decreases by exactly ``step_len`` per step.
            distances[alive] = np.maximum(0.0, distances[alive] - step_len)

            if record_traj:
                current = directions * distances[:, None]
                for i in range(num_drones):
                    if alive[i]:
                        trajectories[i].append(current[i].copy())

            # Terminal phase: attackers reaching the target may hit it.
            reached = alive & (distances < target_r)
            if reached.any():
                for idx in np.flatnonzero(reached):
                    if is_attacker[idx] and rng.random() < terminal_prob:
                        return finish(True)
                alive[reached] = False  # expended / passed the target

            # Air defence: limited channels, decoy dilution, scout jamming.
            in_zone = alive & (distances < detect_r)
            if in_zone.any():
                in_zone_idx = np.flatnonzero(in_zone)
                pool_size = len(in_zone_idx) + decoy_count
                n_targets = min(channels, pool_size)
                if n_targets > 0:
                    chosen_pool = rng.choice(pool_size, size=n_targets, replace=False)
                    chosen = [int(in_zone_idx[p]) for p in chosen_pool if p < len(in_zone_idx)]
                    if chosen:
                        scouts_in_zone = int((in_zone & ~is_attacker).sum())
                        jam = max(jam_min, jam_per_scout**scouts_in_zone)
                        p_step = min(1.0, intercept_prob * jam)
                        rolls = rng.random(len(chosen))
                        for drone_idx, roll in zip(chosen, rolls):
                            if roll < p_step:
                                alive[drone_idx] = False

        return finish(False)
