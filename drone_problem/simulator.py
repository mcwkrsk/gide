"""Monte Carlo air-defence simulator for drone-swarm tactics.

Model (2D field, target starts at the origin):

* Every drone starts on a circle around the target and homes at it.
  Start angles/radii follow the tactic: ``scout_formation`` arranges the
  scouts, ``attack_pattern`` arranges wave timing and approach axes of
  the attackers (see :meth:`DroneSimulator._start_layout`).
* Only attackers carry a warhead.  Scouts jam the air defence: while a
  scout is alive inside the detection zone it multiplies the intercept
  probability by ``SCOUT_JAM_PER_SCOUT`` (bounded below).
* Air defence is sectorised into four quadrants.  Each sector can run
  ``AD_CHANNELS_PER_SECTOR`` simultaneous engagements per step, picking
  targets uniformly among the drones in its sector inside the zone, plus
  a sector share of ``DECOY_COUNT`` phantom tracks when decoys are used.
  Concentrating arrivals in one sector/wave therefore saturates fewer
  channels than spreading them over sectors and waves.  Every engagement
  (including shots wasted on decoys) consumes one interceptor from the
  finite ``INTERCEPTOR_STOCK``; an empty stock disarms the defence.
* Altitude is a trade-off: the low band is hardest to intercept
  (modifier 0.6) but terrain/turbulence degrades terminal accuracy
  (factor 0.9).  Mid/high bands keep full terminal accuracy.
* Each run redraws wind (up to ``WIND_MAX_SPEED``) and target velocity
  (up to ``TARGET_SPEED_MAX``).  Both shift per-drone closing speeds and
  the recorded paths, and reduce terminal accuracy.  Reaching the target
  is not automatic victory: terminal accuracy also drops when the
  approach speed exceeds ``TERMINAL_SPEED_THRESHOLD``.  A miss expends
  the attacker; the run continues with the remaining drones.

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
import math
from typing import cast

import numpy as np

from gide.interfaces import EvaluationResult, Idea, Simulator

from .config import SIM_CONFIG
from .idea import DroneIdea


class DroneSimulator(Simulator):
    """Scores tactics by Monte Carlo simulation.

    Args:
        config: Simulator configuration (defaults to ``SIM_CONFIG``).
            The mapping is copied; nested tables are treated as read-only.
        seed: Base seed for the order-independent per-evaluation streams.
    """

    def __init__(self, config: dict | None = None, seed: int = 42) -> None:
        self.cfg: dict = dict(config) if config is not None else dict(SIM_CONFIG)
        self.seed = int(seed)
        self._evasion_mods: dict[str, float] = self.cfg["EVASION_MODIFIERS"]
        self._altitude_mods: dict[str, float] = self.cfg["ALTITUDE_MODIFIERS"]
        fingerprint_payload = json.dumps(self.cfg, sort_keys=True, default=str)
        self._config_fingerprint = hashlib.sha256(fingerprint_payload.encode()).hexdigest()

    # -- Introspection used by CachingSimulator -----------------------------

    @property
    def config_fingerprint(self) -> str:
        """Hash of the full configuration; part of every cache key."""
        return self._config_fingerprint

    @property
    def params(self) -> dict:
        """Legacy alias for the configuration mapping."""
        return self.cfg

    def effective_signature(self, idea: DroneIdea) -> dict:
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

    def evaluate(self, idea: Idea) -> float:
        """Return the scalar fitness (see :meth:`fitness_from_probability`)."""
        return self.evaluate_detailed(idea).fitness

    def evaluate_detailed(self, idea: Idea) -> EvaluationResult:
        """Estimate the hit probability and encode the scalar fitness."""
        idea = cast(DroneIdea, idea)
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
                "ad_channels_per_sector": self._channels_per_sector(),
                "interceptor_stock": int(self.cfg.get("INTERCEPTOR_STOCK", 0)),
            },
        )

    def _channels_per_sector(self) -> int:
        if "AD_CHANNELS_PER_SECTOR" in self.cfg:
            return int(self.cfg["AD_CHANNELS_PER_SECTOR"])
        return int(self.cfg.get("AD_CHANNELS", 3))

    @staticmethod
    def fitness_from_probability(hit_probability: float, total_drones: int, cfg: dict | None = None) -> float:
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

    def compute_hit_probability(self, idea: DroneIdea, n_runs: int | None = None) -> float:
        """Estimate P(at least one attacker destroys the target)."""
        runs = int(n_runs) if n_runs is not None else int(self.cfg["NUM_MONTE_CARLO_RUNS"])
        rng = self._derive_rng(idea, salt="evaluation")
        intercept_prob = self._base_intercept_prob(idea)
        successes = sum(1 for _ in range(runs) if self._simulate_once(idea, intercept_prob, rng))
        return successes / runs if runs > 0 else 0.0

    def simulate_trajectory(self, idea: DroneIdea) -> tuple[list[list[np.ndarray]], list[bool]]:
        """Run one illustrative simulation and return trajectories.

        Returns:
            ``(trajectories, survived)`` where ``trajectories[i]`` is the
            list of positions of drone *i* (scouts first, then attackers)
            and ``survived[i]`` tells whether it was still flying when
            the run ended.
        """
        trajectories, survived, _ = self.simulate_trajectory_with_target(idea)
        return trajectories, survived

    def simulate_trajectory_with_target(
        self, idea: DroneIdea
    ) -> tuple[list[list[np.ndarray]], list[bool], list[np.ndarray]]:
        """Like :meth:`simulate_trajectory`, plus the target path.

        The third return value holds one target position per recorded
        step (starting at the origin), for animated visualisation.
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
        """Probability that an attacker reaching the target destroys it.

        Combines the approach-speed penalty with the altitude-band factor
        (low altitude: harder to intercept, worse terminal accuracy).
        Wind/target motion factors are applied per run in the loop.
        """
        speed = float(idea.params["approach_speed"])
        threshold = float(self.cfg["TERMINAL_SPEED_THRESHOLD"])
        penalty = float(self.cfg["TERMINAL_PENALTY_PER_MPS"])
        floor = float(self.cfg["TERMINAL_MIN_PROB"])
        factors = self.cfg.get("TERMINAL_ALTITUDE_FACTORS", {})
        alt_factor = float(factors.get(self._get_altitude_band(float(idea.params["altitude"])), 1.0))
        prob = (1.0 - max(0.0, speed - threshold) * penalty) * alt_factor
        return max(floor, min(1.0, prob))

    def _get_altitude_band(self, altitude: float) -> str:
        """Return the altitude band containing ``altitude`` (default mid)."""
        bands = self.cfg.get("ALTITUDE_BANDS") or self.cfg.get("ALTITUDE_FACTOR", {})
        for band, (lo, hi) in bands.items():
            if lo <= altitude <= hi:
                return band
        return "mid"

    @staticmethod
    def _sector_for_angle(angle: float) -> int:
        """Quadrant index (0..3) for a heading angle in radians."""
        return min(3, int((angle % (2.0 * math.pi)) // (math.pi / 2.0)))

    # -- Start layout -------------------------------------------------------------

    def _start_layout(
        self, idea: DroneIdea, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute start positions from formation/pattern choices.

        Returns ``(positions, unit_directions, radii, is_attacker, angles)``
        with scouts first.  Angles set the approach sectors; radii set
        wave timing, which interacts with the per-sector channel limit.
        Sector centres are at π/4 + k·π/2 so concentrated waves fall
        inside a single quadrant.
        """
        params = idea.params
        start_r = float(self.cfg["START_RADIUS"])
        n_scouts = idea.scout_count
        n_attackers = idea.attacker_count

        # --- Scouts -------------------------------------------------------
        scout_angles: np.ndarray = np.zeros(n_scouts)
        scout_radii: np.ndarray = np.full(n_scouts, start_r)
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
        attacker_angles: np.ndarray = np.zeros(n_attackers)
        attacker_radii: np.ndarray = np.full(n_attackers, start_r)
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
                # Two opposite sector centres; second wave slightly delayed.
                for i in range(n_attackers):
                    if i % 2 == 0:
                        attacker_angles[i] = np.pi / 4 + rng.uniform(-0.05, 0.05)
                        attacker_radii[i] = start_r
                    else:
                        attacker_angles[i] = 5 * np.pi / 4 + rng.uniform(-0.05, 0.05)
                        attacker_radii[i] = start_r + 10.0
            elif pattern == "swarm":
                # Evenly spread axes in four staggered waves.
                for i in range(n_attackers):
                    attacker_angles[i] = 2.0 * np.pi * i / n_attackers + rng.uniform(-0.04, 0.04)
                    attacker_radii[i] = start_r + (i % 4) * 12.0
            else:  # "frontal" (and fallback): one simultaneous wave, one sector.
                attacker_angles = np.pi / 4 + rng.uniform(-0.04, 0.04, n_attackers)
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
        return positions, directions, radii, is_attacker, angles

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
        ``record_traj=True`` returns ``(trajectories, alive_flags,
        target_positions)``.  The loop is scalar (plain lists) because
        swarms are tiny; this keeps Monte Carlo estimation fast enough
        for the optimiser's evaluation budgets.
        """
        params = idea.params
        speed = float(params["approach_speed"])
        dt = float(self.cfg["DT"])
        target_r = float(self.cfg["TARGET_HIT_RADIUS"])
        detect_r = float(self.cfg["DETECTION_RADIUS"])
        max_steps = int(self.cfg["SIMULATION_STEPS"])
        channels = self._channels_per_sector()
        decoy_count = int(self.cfg.get("DECOY_COUNT", 0)) if params.get("use_decoy") else 0
        jam_per_scout = float(self.cfg.get("SCOUT_JAM_PER_SCOUT", 1.0))
        jam_min = float(self.cfg.get("SCOUT_JAM_MIN_FACTOR", 0.0))
        stock = int(self.cfg.get("INTERCEPTOR_STOCK", 10**9))

        positions, directions, radii, is_attacker_np, angles = self._start_layout(idea, rng)
        num_drones = len(radii)
        is_attacker = [bool(v) for v in is_attacker_np.tolist()]

        # Per-run wind and target motion (reduced-order homing model).
        wind_max = float(self.cfg.get("WIND_MAX_SPEED", 0.0))
        wind_mag = float(rng.uniform(0.0, wind_max)) if wind_max > 0 else 0.0
        wind_ang = float(rng.uniform(0.0, 2.0 * math.pi)) if wind_max > 0 else 0.0
        wx, wy = wind_mag * math.cos(wind_ang), wind_mag * math.sin(wind_ang)
        target_max = float(self.cfg.get("TARGET_SPEED_MAX", 0.0))
        target_mag = float(rng.uniform(0.0, target_max)) if target_max > 0 else 0.0
        target_ang = float(rng.uniform(0.0, 2.0 * math.pi)) if target_max > 0 else 0.0
        tvx, tvy = target_mag * math.cos(target_ang), target_mag * math.sin(target_ang)
        wind_factor = max(0.5, 1.0 - wind_mag * float(self.cfg.get("WIND_TERMINAL_PENALTY", 0.0)))
        target_factor = max(0.5, 1.0 - target_mag * float(self.cfg.get("TARGET_TERMINAL_PENALTY", 0.0)))
        terminal_prob = min(1.0, self._terminal_hit_probability(idea) * wind_factor * target_factor)
        drift_factor = float(self.cfg.get("WIND_DRIFT_FACTOR", 0.5))

        dirs = [(float(x), float(y)) for x, y in directions.tolist()]
        dist = [float(v) for v in radii.tolist()]
        start_radii = list(dist)
        sectors = [self._sector_for_angle(float(a)) for a in angles.tolist()]
        closing: list[float] = []
        wind_perp: list[float] = []
        for dx, dy in dirs:
            closing_rate = speed - (wx * dx + wy * dy) + (tvx * dx + tvy * dy)
            closing.append(max(0.5, closing_rate))
            wind_perp.append(wx * (-dy) + wy * dx)

        alive = [True] * num_drones
        trajectories: list[list[np.ndarray]] = [[] for _ in range(num_drones)]
        target_positions: list[np.ndarray] = []
        if record_traj:
            for i in range(num_drones):
                trajectories[i].append(positions[i].copy())
            target_positions.append(np.array([0.0, 0.0]))

        def finish(success: bool):
            if record_traj:
                return trajectories, list(alive), target_positions
            return success

        if num_drones == 0 or not any(is_attacker):
            return finish(False)

        for step in range(1, max_steps + 1):
            if not any(alive[i] for i in range(num_drones) if is_attacker[i]):
                break
            elapsed = step * dt

            for i in range(num_drones):
                if alive[i]:
                    dist[i] = max(0.0, dist[i] - closing[i] * dt)

            if record_traj:
                tx, ty = tvx * elapsed, tvy * elapsed
                target_positions.append(np.array([tx, ty]))
                for i in range(num_drones):
                    if not alive[i]:
                        continue
                    dx, dy = dirs[i]
                    blend = 1.0 - dist[i] / start_radii[i] if start_radii[i] > 0 else 1.0
                    if start_radii[i] > 0:
                        ratio = dist[i] / start_radii[i]
                        lateral = wind_perp[i] * elapsed * drift_factor * ratio
                    else:
                        lateral = 0.0
                    px = dx * dist[i] + tx * blend + (-dy) * lateral
                    py = dy * dist[i] + ty * blend + dx * lateral
                    trajectories[i].append(np.array([px, py]))

            # Terminal phase: attackers reaching the target may hit it.
            reached = [i for i in range(num_drones) if alive[i] and dist[i] < target_r]
            if reached:
                hit = False
                for idx in reached:
                    if is_attacker[idx] and float(rng.random()) < terminal_prob:
                        hit = True
                        break
                if hit:
                    return finish(True)
                for idx in reached:
                    alive[idx] = False  # expended / passed the target

            # Air defence: sector channels, decoy dilution, jamming, stock.
            if stock <= 0:
                continue
            in_zone = [i for i in range(num_drones) if alive[i] and dist[i] < detect_r]
            if not in_zone:
                continue
            scouts_in_zone = sum(1 for i in in_zone if not is_attacker[i])
            jam = max(jam_min, jam_per_scout**scouts_in_zone)
            p_step = min(1.0, intercept_prob * jam)
            by_sector: dict[int, list[int]] = {}
            for i in in_zone:
                by_sector.setdefault(sectors[i], []).append(i)
            occupied = sorted(by_sector)
            for sector_pos, sector in enumerate(occupied):
                if stock <= 0:
                    break
                idxs = by_sector[sector]
                if decoy_count and occupied:
                    decoys_here = decoy_count // len(occupied) + (1 if sector_pos < decoy_count % len(occupied) else 0)
                else:
                    decoys_here = 0
                pool_size = len(idxs) + decoys_here
                n_targets = min(channels, pool_size, stock)
                if n_targets <= 0:
                    continue
                priorities = [float(rng.random()) for _ in range(pool_size)]
                chosen = sorted(range(pool_size), key=priorities.__getitem__)[:n_targets]
                stock -= n_targets
                for pool_pos in chosen:
                    if pool_pos < len(idxs) and float(rng.random()) < p_step:
                        alive[idxs[pool_pos]] = False

        return finish(False)
