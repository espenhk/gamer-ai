from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from framework.base_reward import RewardCalculatorBase
from games.tmnf.curiosity import CuriosityModule
from games.tmnf.state import StateData

logger = logging.getLogger(__name__)

_TRACK_REGISTRY = Path(__file__).parent / "tracks" / "registry.yaml"
_FALLBACK_PAR_TIME_S = 60.0
# The finish-time penalty never takes away more than this share of finish_bonus.
_MAX_FINISH_TIME_PENALTY_FRACTION = 0.5


def track_par_time_s(track_name: str, registry_path: Path = _TRACK_REGISTRY) -> float:
    """Return the registry's ``default_par_time_s`` for *track_name*.

    Accepts ``a03`` and ``a03_centerline``.  Falls back to 60 s, with a log
    line, when the registry has no par for the track.
    """
    with open(registry_path) as f:
        registry = yaml.safe_load(f) or {}
    for name in (track_name, track_name.removesuffix("_centerline")):
        par = (registry.get(name) or {}).get("default_par_time_s")
        if par is not None:
            logger.info("par_time_s not set: using %.1f s from the track registry (%s)", par, name)
            return float(par)
    logger.warning(
        "par_time_s not set and track %r has no default_par_time_s in %s: using %.1f s",
        track_name,
        registry_path,
        _FALLBACK_PAR_TIME_S,
    )
    return _FALLBACK_PAR_TIME_S


@dataclass
class RewardConfig:
    """
    All reward weights in one place.

    Signs:
        Positive weights add reward (encourage the behaviour).
        Negative weights subtract reward (penalise the behaviour).

    The canonical training values live in config/reward_config.yaml (copied into
    each experiment directory on first run).

    Python defaults are kept for backward compatibility and lightweight unit tests.
    Training should still load YAML via RewardConfig.from_yaml().

    Parameters
    ----------
    progress_weight:
        Reward proportional to how far along the track the car advanced this step.
        Large value because this is the primary objective.
    centerline_weight:
        Penalty coefficient for lateral deviation from the centreline (negative).
        Penalty = centerline_weight * |lateral_offset| ** centerline_exp
    centerline_exp:
        Exponent for the centeline penalty (default 2 = quadratic).
        Small drifts are forgiven; large drifts are heavily penalised.
    speed_weight:
        Small reward per m/s to break ties and encourage not braking unnecessarily.
    step_penalty:
        Tiny negative reward every tick so the agent prefers finishing fast.
    finish_bonus:
        One-time bonus when track_progress reaches 1.0.
    finish_time_weight:
        Additional bonus/penalty relative to par_time_s.
        Negative weight means slower = more negative reward.  When
        finish_bonus is positive, the penalty is clipped to half of it, so a
        finishing step always pays at least half of finish_bonus.
    par_time_s:
        Reference lap time in seconds for the finish_time_weight calculation.
        ``None`` (default) takes the track's ``default_par_time_s`` from
        tracks/registry.yaml.  TMNFAdapter.decorate_reward_cfg() writes the
        number into the experiment's copy; otherwise it is resolved on
        construction.
    accel_bonus:
        Flat reward every step the throttle is pressed AND the car's speed
        actually increased (curr speed > prev speed).  Prevents the policy
        from preferring coast actions without rewarding wall-stuck spinning.
    airborne_penalty:
        Applied when the car has ≤1 wheel in contact AND vertical_offset ≤ 0
        (below or beside the centreline — not a legitimate jump).
    lidar_wall_weight:
        Penalty = lidar_wall_weight * (1 - min_ray)^2, where min_ray is the
        nearest wall distance normalised to [0, 1].  Set to 0.0 when n_lidar_rays=0.
    crash_threshold_m:
        The env ends the episode when |lateral_offset| exceeds this (metres).
    no_progress_patience_ticks:
        Opt-in grace-period termination (issue #492): end the episode when the
        car has not got more than 0.77 m further along the centerline than the
        episode's best for this many consecutive game ticks, independent of
        crash_threshold_m.  ``0`` (default) disables the check, matching
        pre-#492 behaviour.  Mirrors tmrl's ``FAILURE_COUNTDOWN``.
    no_progress_min_ticks:
        Minimum game ticks that must elapse in the episode before
        no_progress_patience_ticks can end it.  Prevents the check firing
        during the very start of an episode.  Mirrors tmrl's ``MIN_STEPS``.
        Only relevant when no_progress_patience_ticks > 0.
    curiosity_type:
        Optional exploration bonus: ``"none"`` (default, disabled),
        ``"icm"`` for the Intrinsic Curiosity Module (Pathak et al. 2017)
        or ``"rnd"`` for Random Network Distillation (Burda et al. 2018).
        When enabled, ``curiosity_weight`` multiplies the intrinsic reward
        before it is added to the extrinsic reward.
    curiosity_weight:
        Scale of the intrinsic reward (``0.0`` = disabled, same as
        ``curiosity_type: none``).  Tune relative to ``progress_weight``.
    curiosity_feature_dim / curiosity_hidden_size / curiosity_lr /
    curiosity_beta / curiosity_seed:
        Architecture and optimiser hyperparameters of the curiosity model.
        ``beta`` controls the forward vs inverse loss balance for ICM only.
    """

    progress_weight: float = 10.0
    centerline_weight: float = -0.5
    centerline_exp: float = 2.0
    speed_weight: float = 0.05
    step_penalty: float = -0.01
    finish_bonus: float = 100.0
    finish_time_weight: float = -0.1
    par_time_s: float | None = None
    accel_bonus: float = 0.5
    airborne_penalty: float = -1.0
    lidar_wall_weight: float = 0.0
    crash_threshold_m: float = 25.0
    no_progress_patience_ticks: int = 0
    no_progress_min_ticks: int = 0
    track_name: str = "a03"
    centerline_path: str = "tracks/a03_centerline.npy"

    # --- Curiosity-driven exploration (disabled by default) ---
    curiosity_type: str = "none"  # "none" | "icm" | "rnd"
    curiosity_weight: float = 0.0
    curiosity_feature_dim: int = 8
    curiosity_hidden_size: int = 32
    curiosity_lr: float = 1e-3
    curiosity_beta: float = 0.2  # ICM only
    curiosity_seed: int = 0

    def __post_init__(self) -> None:
        if self.par_time_s is None:
            self.par_time_s = track_par_time_s(self.track_name)

    @classmethod
    def from_yaml(cls, path: str) -> RewardConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        valid_keys = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"{path}: unknown reward config keys: {sorted(unknown)}\nValid keys: {sorted(valid_keys)}")
        return cls(**data)


class RewardCalculator(RewardCalculatorBase):
    """Reward computation — call compute() every RL step.

    Stateless w.r.t. the extrinsic reward.  When a :class:`CuriosityModule`
    is attached, the calculator also produces an intrinsic reward bonus
    computed from the (prev_obs, action, curr_obs) triple supplied via the
    *info* dict; the module updates itself online on every step.
    """

    def __init__(
        self,
        config: RewardConfig,
        curiosity: CuriosityModule | None = None,
    ) -> None:
        self.config = config
        self._curiosity = curiosity

    @property
    def curiosity(self) -> CuriosityModule | None:
        return self._curiosity

    def reset(self) -> None:
        if self._curiosity is not None:
            self._curiosity.reset_episode()

    def _compute_all(
        self,
        prev_state: StateData,
        curr_state: StateData,
        finished: bool,
        elapsed_s: float,
        info: dict,
        n_ticks: int = 1,
    ) -> tuple[float, dict[str, float]]:
        """Internal implementation shared by compute() and compute_with_components().

        Returns
        -------
        (total_reward, components)
            ``total_reward`` is the scalar sum of all terms.
            ``components`` maps each named term to its individual contribution.
        """
        cfg = self.config
        accelerating = bool(info.get("accelerating", False))
        lidar_rays = info.get("lidar_rays")
        components: dict[str, float] = {}

        # Progress: reward for advancing along the track this step.
        progress = 0.0
        if curr_state.track_progress is not None and prev_state.track_progress is not None:
            delta = curr_state.track_progress - prev_state.track_progress
            progress = delta * cfg.progress_weight
        components["progress"] = progress

        # Centerline: quadratic penalty for lateral deviation.
        # Scaled by n_ticks: the car was off-centreline for this many game ticks.
        centerline = 0.0
        if curr_state.lateral_offset is not None:
            centerline = cfg.centerline_weight * abs(curr_state.lateral_offset) ** cfg.centerline_exp * n_ticks
        components["centerline"] = centerline

        # Speed: small reward for going fast.
        # Scaled by n_ticks: the car was travelling at this speed for this many ticks.
        speed = cfg.speed_weight * curr_state.velocity.magnitude() * n_ticks
        components["speed"] = speed

        # Acceleration bonus: nudge the policy away from coasting.
        # Only awarded when the throttle is pressed AND the car's speed actually
        # increased this step (curr speed > prev speed), preventing rewards while
        # the car is stuck against a wall and spinning.
        # Scaled by n_ticks because the action was held for that many game ticks.
        accel_bonus = 0.0
        if accelerating:
            prev_speed = prev_state.velocity.magnitude()
            curr_speed = curr_state.velocity.magnitude()
            if curr_speed > prev_speed:
                accel_bonus = cfg.accel_bonus * n_ticks
        components["accel_bonus"] = accel_bonus

        # Time cost: constant small penalty per tick, scaled by ticks covered.
        step_penalty = cfg.step_penalty * n_ticks
        components["step_penalty"] = step_penalty

        # Finish: one-time bonus + time-relative bonus.
        finish_bonus = 0.0
        finish_time = 0.0
        if finished:
            finish_bonus = cfg.finish_bonus
            over_par = elapsed_s - cfg.par_time_s
            finish_time = cfg.finish_time_weight * over_par  # negative if slow
            if cfg.finish_bonus > 0.0:
                finish_time = max(finish_time, -_MAX_FINISH_TIME_PENALTY_FRACTION * cfg.finish_bonus)
        components["finish_bonus"] = finish_bonus
        components["finish_time"] = finish_time

        # Airborne penalty: only when below or beside the centerline.
        # Scaled by n_ticks: the car was airborne for this many game ticks.
        airborne = 0.0
        if curr_state.vertical_offset is not None:
            wheels_in_contact = sum(w.contact for w in curr_state.wheels)
            is_airborne = wheels_in_contact <= 1
            # vertical_offset > 0 → car is above centerline → legitimate jump → no penalty
            if is_airborne and curr_state.vertical_offset <= 0.0:
                airborne = cfg.airborne_penalty * n_ticks
        components["airborne"] = airborne

        # Lidar wall proximity: quadratic penalty for the nearest detected wall.
        lidar_wall = 0.0
        if lidar_rays is not None and len(lidar_rays) > 0 and cfg.lidar_wall_weight != 0.0:
            min_ray = float(np.min(lidar_rays))
            lidar_wall = cfg.lidar_wall_weight * (1.0 - min_ray) ** 2
        components["lidar_wall"] = lidar_wall

        # Intrinsic curiosity bonus (ICM / RND).
        # Disabled when no module is attached or the weight is zero — the
        # extrinsic reward above is then bit-for-bit identical to the
        # pre-curiosity calculator (backward compatibility).
        # Scaled by n_ticks so the intrinsic-vs-extrinsic ratio is invariant
        # to skip-event frequency, matching the other per-tick components.
        curiosity = 0.0
        if self._curiosity is not None and cfg.curiosity_weight != 0.0:
            prev_obs = info.get("prev_obs")
            curr_obs = info.get("curr_obs")
            action = info.get("action")
            if prev_obs is not None and curr_obs is not None and action is not None:
                r_intrinsic = self._curiosity.reward(prev_obs, action, curr_obs)
                self._curiosity.update(prev_obs, action, curr_obs)
                curiosity = cfg.curiosity_weight * r_intrinsic * n_ticks
        components["curiosity"] = curiosity

        total = sum(components.values())
        return total, components

    def compute(
        self,
        prev_state: StateData,
        curr_state: StateData,
        finished: bool,
        elapsed_s: float,
        info: dict,
        n_ticks: int = 1,
    ) -> float:
        """Compute reward for one RL step.

        Game-specific signals are passed through *info* rather than as extra
        positional arguments so that the signature matches RewardCalculatorBase:

            info["accelerating"]  bool    — whether the throttle was pressed
            info["lidar_rays"]    ndarray — LIDAR wall-distance rays (optional)
            info["prev_obs"]      ndarray — previous obs vector (curiosity only)
            info["curr_obs"]      ndarray — current  obs vector (curiosity only)
            info["action"]        ndarray — action taken         (curiosity only)
        """
        total, _ = self._compute_all(prev_state, curr_state, finished, elapsed_s, info, n_ticks)
        return total

    def compute_with_components(
        self,
        prev_state: StateData,
        curr_state: StateData,
        finished: bool,
        elapsed_s: float,
        info: dict,
        n_ticks: int = 1,
    ) -> tuple[float, dict]:
        """Like compute(), but also returns a per-component breakdown.

        Returns
        -------
        (total_reward, components)
            ``total_reward`` is identical to what :meth:`compute` returns.
            ``components`` is a ``dict[str, float]`` with keys:
            ``progress``, ``centerline``, ``speed``, ``accel_bonus``,
            ``step_penalty``, ``finish_bonus``, ``finish_time``,
            ``airborne``, ``lidar_wall``, ``curiosity``.
        """
        return self._compute_all(prev_state, curr_state, finished, elapsed_s, info, n_ticks)
