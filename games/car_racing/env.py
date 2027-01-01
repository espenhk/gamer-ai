"""CarRacing Gymnasium environment.

Wraps the ``CarRacing-v3`` environment from gymnasium.  Requires the
``box2d-py`` and ``pygame`` extras::

    pip install gymnasium[box2d]

If those packages are not installed, importing this module raises
``ImportError``.  The entry point in ``main.py`` converts that to a
``ValueError`` with a helpful message.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

# Optional dependency — raises ImportError if box2d extras not installed.
try:
    import gymnasium as gym
    from gymnasium.envs.box2d import CarRacing  # noqa: F401
except ImportError as _exc:
    raise ImportError(
        "CarRacing-v3 requires optional gymnasium box2d extras.  Install with:\n"
        "    pip install gymnasium[box2d]\n"
        "This also requires pygame and box2d-py."
    ) from _exc

from gymnasium import spaces

from framework.base_env import BaseGameEnv
from framework.cnn_policy import check_pixel_obs_compatible
from framework.evaluate import HELD_OUT_SEED_BASE, HELD_OUT_SEED_COUNT
from games.car_racing.obs_spec import LOOKAHEAD_STEPS, build_car_racing_obs_spec_from_steps
from games.car_racing.render_skip import skip_state_pixel_render
from games.car_racing.reward import NATIVE_STEP_REWARD, CarRacingRewardCalculator, CarRacingRewardConfig

logger = logging.getLogger(__name__)


def _wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CarRacingEnv(BaseGameEnv):
    """Gymnasium wrapper around CarRacing-v3.

    Converts the pixel observation into a compact feature vector compatible
    with the WeightedLinearPolicy framework: car-physics features (speed,
    angular velocity, wheel spin, control inputs) plus track-relative
    perception features (lateral offset, heading error, progress, and a
    lookahead schedule of upcoming curvature) derived from
    ``env.unwrapped.track`` — the centreline checkpoint list CarRacing-v3
    already builds internally. Mirrors the TMNF obs_spec.py pattern
    (see games/tmnf/obs_spec.py) so a driving agent can anticipate turns
    instead of only reacting to its own physics state.

    Parameters
    ----------
    reward_config :
        CarRacingRewardConfig instance.  If None, uses Python defaults.
    max_episode_steps :
        Maximum steps per episode (gymnasium default: 1000).
    continuous :
        If True, use continuous action space (default).  If False, use
        discrete actions.
    lookahead_steps :
        Checkpoint-index offsets ahead of the car's nearest centreline point
        to include in the observation. If None, uses the legacy 3-point
        default (see games/car_racing/obs_spec.py::LOOKAHEAD_STEPS).
    skip_state_render :
        Do not draw the 96x96 image that ``CarRacing.step`` produces and this
        wrapper discards (see games/car_racing/render_skip.py). Results are
        identical either way. Set False to read pixels from the wrapped env.
        Ignored (the image is drawn) if ``car_racing`` is registered as a
        pixel-observation game, and while the wrapped env has a ``render_mode``.
        Check :attr:`renders_observation_image` before using the image.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        reward_config: CarRacingRewardConfig | None = None,
        max_episode_steps: int = 1000,
        continuous: bool = True,
        lookahead_steps: list[int] | None = None,
        skip_state_render: bool = True,
    ) -> None:
        super().__init__()

        self._reward_config = reward_config or CarRacingRewardConfig()
        self._reward_calc = CarRacingRewardCalculator(self._reward_config)
        self._max_episode_steps = max_episode_steps
        self._off_track_steps = 0
        self._off_track_run = 0  # consecutive off-track steps (termination counter)
        self._last_centre_dist = 0.0

        # Resolve the lookahead schedule once so obs_dim and the observation
        # space agree (mirrors games/tmnf/env.py, issue #493).
        self._lookahead_steps = lookahead_steps if lookahead_steps is not None else list(LOOKAHEAD_STEPS)
        self._obs_dim = build_car_racing_obs_spec_from_steps(self._lookahead_steps).dim

        self._env = gym.make(
            "CarRacing-v3",
            continuous=continuous,
            max_episode_steps=max_episode_steps,
        )
        # A game registered for pixel observations needs the real image, whatever was asked.
        wants_pixels = check_pixel_obs_compatible("car_racing")[0]
        self._skips_state_render = (
            skip_state_render and not wants_pixels and skip_state_pixel_render(self._env.unwrapped)
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Track seed for the next reset (common_episode_seeds); used once.
        self._episode_seed: int | None = None

        self._step_count: int = 0
        self._native_return: float = 0.0
        # Off-track cut-off: whether it ends episodes (see play_out_episodes) and
        # the step at which it fired (or would have), per episode.
        self._off_track_ends_episode = True
        self._cutoff_step: int | None = None
        self._prev_info: dict = {}
        self._last_action: np.ndarray = np.zeros(3, dtype=np.float32)
        # Cached centreline, resolved on reset() from env.unwrapped.track:
        # (alpha, beta, x, y) per checkpoint -> track_beta (heading) / track_xy (position).
        self._track_beta: np.ndarray | None = None
        self._track_xy: np.ndarray | None = None

    @property
    def renders_observation_image(self) -> bool:
        """Whether ``reset``/``step`` of the wrapped env draw their 96x96 image.

        False means that image is all zeros. Anything that reads pixels must
        check this (or pass ``skip_state_render=False``) before using them.
        """
        return not self._skips_state_render or self._env.unwrapped.render_mode is not None

    def set_episode_seed(self, seed: int, episode: int = 0) -> None:
        """Make the next ``reset()`` build the track of ``(seed, episode)``.

        Used by ``common_episode_seeds``, so that every candidate of a
        generation drives the same tracks.
        """
        derived = int(np.random.SeedSequence([seed, episode]).generate_state(1)[0])
        if HELD_OUT_SEED_BASE <= derived < HELD_OUT_SEED_BASE + HELD_OUT_SEED_COUNT:
            derived += HELD_OUT_SEED_COUNT  # training never drives a held-out track
        self._episode_seed = derived

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        if seed is None:
            seed = self._episode_seed
        self._episode_seed = None
        super().reset(seed=seed)

        # ``_raw_obs`` is the pixel image, unused and by default NOT drawn (all zeros).
        # To add a pixel observation, construct this env with skip_state_render=False
        # and check renders_observation_image. See render_skip.py.
        _raw_obs, info = self._env.reset(seed=seed, options=options)
        self._step_count = 0
        self._native_return = 0.0
        self._cutoff_step = None
        self._off_track_steps = 0
        self._off_track_run = 0
        self._prev_info = info
        self._last_action = np.zeros(3, dtype=np.float32)
        self._reward_calc.reset()

        track = np.array(self._env.unwrapped.track, dtype=np.float64)
        self._track_beta = track[:, 1]
        self._track_xy = track[:, 2:4]

        return self._build_obs(), info

    @property
    def max_episode_steps(self) -> int:
        """The step cap of an episode, recorded by ``--eval``."""
        return self._max_episode_steps

    def play_out_episodes(self) -> None:
        """Do not end episodes at the off-track cut-off (used by ``--eval``).

        Episodes then run as in plain ``CarRacing-v3``, so ``standard_score`` is
        exact.  The step reward stays the training reward of the same actions:
        the step where training would have cut off carries the cut-off's charge,
        and later steps give 0 because the training episode is over.
        """
        self._off_track_ends_episode = False

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        # CarRacing-v2 uses [steer, gas, brake] in [-1,1] × [0,1] × [0,1].
        car_action = np.array(
            [
                float(action[0]),  # steer
                float(action[1]),  # gas
                float(action[2]),  # brake
            ],
            dtype=np.float32,
        )

        # Blank unless renders_observation_image: see the note in reset().
        _raw_obs, native_reward, terminated, truncated, info = self._env.step(car_action)

        self._step_count += 1
        self._last_action = car_action

        info["native_reward"] = float(native_reward)
        self._native_return += float(native_reward)
        car = self._env.unwrapped.car
        vx, vy = car.hull.linearVelocity
        info["speed_ms"] = float(np.hypot(vx, vy))
        info.setdefault("termination_reason", None)

        # Build the observation first: it refreshes ``_last_centre_dist``, which the
        # off-track termination below needs.
        obs = self._build_obs()

        # Off-track bookkeeping.  Per-episode scalars only (no per-step storage),
        # all reset in reset().  ``_off_track_steps`` feeds the analytics fraction;
        # ``_off_track_run`` counts *consecutive* off-track steps for termination.
        tracking = self._reward_config.crash_threshold_m > 0  # <= 0 switches the feature off
        if tracking and self._last_centre_dist > self._reward_config.crash_threshold_m:
            self._off_track_steps += 1
            self._off_track_run += 1
        else:
            self._off_track_run = 0

        already_cut = self._cutoff_step is not None
        if terminated:
            # CarRacing-v3 sets terminated=True both on finishing the lap and on
            # driving out of the playfield; info["lap_finished"] (set by the env
            # itself alongside `terminated`) is what actually distinguishes the two.
            info["termination_reason"] = "finish" if info.get("lap_finished", True) else "crash"
        elif truncated:
            info["termination_reason"] = "timeout"
        elif (
            not already_cut
            and self._reward_config.crash_threshold_m > 0
            and self._off_track_run >= max(1, int(self._reward_config.off_track_patience_steps))
        ):
            # Far from the road for `off_track_patience_steps` steps in a row.
            self._cutoff_step = self._step_count
            if self._off_track_ends_episode:
                terminated = True
                info["termination_reason"] = "crash"
            # Time cost of the steps training does not run; applied by the reward calculator.
            info["off_track_remaining_steps"] = max(0, self._max_episode_steps - self._step_count)

        reward = self._reward_calc.compute(
            prev_state=None,
            curr_state=None,
            finished=info["termination_reason"] == "finish",
            elapsed_s=self._step_count / 50.0,  # approx 50 steps/s
            info=info,
        )
        if already_cut:
            reward = 0.0  # only reachable when playing out: training's episode has ended

        info["centreline_dist_m"] = self._last_centre_dist
        info["episode_off_track_step_fraction"] = self._off_track_steps / self._step_count
        info["episode_ever_off_track"] = self._off_track_steps > 0
        if terminated or truncated:
            self._add_episode_summary(info)
        return obs, reward, terminated, truncated, info

    def _add_episode_summary(self, info: dict) -> None:
        """Put the unshaped outcome of the finished episode into *info*.

        ``episode_native_return`` is the sum of Gymnasium's own step rewards.
        ``standard_score`` equals it, and is Gymnasium's score, unless the
        off-track cut-off ended the episode.  Then it is an *estimate*
        (``standard_score_estimated``) that charges 0.1 for each step not run:
        too high if the car would have left the playfield (-100), too low if it
        would have returned to the track and visited more tiles.
        """
        finished = info["termination_reason"] == "finish"
        cut_off = self._cutoff_step is not None
        estimated = cut_off and self._off_track_ends_episode
        remaining = int(info.get("off_track_remaining_steps", 0)) if estimated else 0
        info["episode_native_return"] = self._native_return
        info["episode_metrics"] = {
            "standard_score": self._native_return + remaining * NATIVE_STEP_REWARD,
            "tiles_visited": int(self._env.unwrapped.tile_visited_count),
            "tiles_total": len(self._env.unwrapped.track),
            "lap_completed": finished,
            "off_track_cutoff": cut_off,
            "standard_score_estimated": estimated,
        }
        if finished:
            info["finish_time_s"] = self._step_count / 50.0  # CarRacing runs at 50 steps/s

    def close(self) -> None:
        self._env.close()

    def _build_obs(self) -> np.ndarray:
        # Raw (unnormalised) feature vector — matches games/car_racing/obs_spec.py's
        # ordering; policies divide by ObsSpec.scales themselves.
        car = self._env.unwrapped.car
        vx, vy = car.hull.linearVelocity
        speed = float(np.hypot(vx, vy))
        angular_vel = float(car.hull.angularVelocity)
        wheel_ang = [float(w.omega) for w in car.wheels]
        steer, gas, brake = (float(v) for v in self._last_action)

        car_x, car_y = car.hull.position
        car_pos = np.array([car_x, car_y], dtype=np.float64)
        car_angle = float(car.hull.angle)
        lateral_offset, yaw_error, track_progress, lookahead = self._track_features(car_pos, car_angle)

        obs = [speed, angular_vel, *wheel_ang, steer, gas, brake, lateral_offset, yaw_error, track_progress]
        for lat, yaw in lookahead:
            obs.append(lat)
            obs.append(yaw)
        return np.array(obs, dtype=np.float32)

    def _track_features(
        self, car_pos: np.ndarray, car_angle: float
    ) -> tuple[float, float, float, list[tuple[float, float]]]:
        """Compute track-relative perception features from the cached
        centreline (set on reset()): signed lateral offset from the
        centreline, heading error vs. track direction, lap progress
        fraction, and (lateral offset, heading change) for each configured
        lookahead checkpoint. Mirrors games/tmnf's centreline projection."""
        n_lookahead = len(self._lookahead_steps)
        self._last_centre_dist = 0.0
        if self._track_xy is None or len(self._track_xy) == 0:
            return 0.0, 0.0, 0.0, [(0.0, 0.0)] * n_lookahead

        deltas = self._track_xy - car_pos
        nearest_idx = int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))
        n = len(self._track_xy)

        # Off-track analytics distance: Euclidean distance to the nearest centreline
        # point.  Deliberately NOT ``lateral_offset`` below: that projects onto
        # (sin b, -cos b), the along-track axis, so it stays ~0 off the road.
        # Euclidean distance needs no axis convention and reuses this search.
        self._last_centre_dist = float(np.sqrt(deltas[nearest_idx] @ deltas[nearest_idx]))
        track_beta = float(self._track_beta[nearest_idx])
        track_point = self._track_xy[nearest_idx]
        # Across-track unit vector pointing to the car's right.  CarRacing lays
        # the road edges out along (cos b, sin b) (see gymnasium's
        # ``_create_track``: road_r = centre + TRACK_WIDTH * (cos b, sin b)) while
        # the direction of travel is (-sin b, cos b), so (cos b, sin b) is the
        # right-hand side (positive = right, matching the documented convention).
        track_right = np.array([np.cos(track_beta), np.sin(track_beta)])

        lateral_offset = float(np.dot(car_pos - track_point, track_right))
        yaw_error = _wrap_to_pi(track_beta - car_angle)
        track_progress = nearest_idx / (n - 1) if n > 1 else 0.0

        lookahead: list[tuple[float, float]] = []
        for step in self._lookahead_steps:
            j = (nearest_idx + step) % n
            waypoint = self._track_xy[j]
            waypoint_beta = float(self._track_beta[j])
            lat = float(np.dot(waypoint - car_pos, track_right))
            yaw = _wrap_to_pi(waypoint_beta - track_beta)
            lookahead.append((lat, yaw))

        return lateral_offset, yaw_error, track_progress, lookahead

    def get_episode_time_limit(self) -> None:
        """Episode length is fixed at construction, so report no adjustable limit.

        The step cap lives in the ``TimeLimit`` wrapper that ``gym.make`` installs
        from ``max_episode_steps``; nothing here changes it afterwards.  Returning
        ``None`` (the ``BaseGameEnv`` default) tells the training loops not to
        run their 25% -> 100% episode-length ramp.  This env used to return a
        number while its setter left the real cap untouched, so the loops
        believed the length was changing and re-baselined their best reward at
        every "ramp step" even though each episode ran the same number of steps.
        """
        return None


def make_env(
    experiment_dir: str | Path,
    max_episode_time_s: float = 20.0,
    lookahead_steps: list[int] | None = None,
    skip_state_render: bool = True,
) -> CarRacingEnv:
    """Factory that wires up a CarRacingEnv from an experiment directory."""
    experiment_dir = Path(experiment_dir)
    reward_cfg_path = experiment_dir / "reward_config.yaml"
    if reward_cfg_path.exists():
        reward_config = CarRacingRewardConfig.from_yaml(str(reward_cfg_path))
    else:
        reward_config = CarRacingRewardConfig()
    max_steps = int(max_episode_time_s * 50)
    return CarRacingEnv(
        reward_config=reward_config,
        max_episode_steps=max_steps,
        lookahead_steps=lookahead_steps,
        skip_state_render=skip_state_render,
    )
