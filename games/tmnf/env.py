"""
TMNFEnv — Gymnasium environment wrapping TMInterface for RL training.

Observation space  (15 + 2*len(lookahead_steps) + n_lidar_rays floats, dtype float32)
--------------------------------------------------------------------------------------
  With the default 3-point lookahead the base dim is 21 (= obs_spec.BASE_OBS_DIM, the
  legacy default); configuring n_lookahead_points / lookahead_step_spacing changes it.
  See games.tmnf.obs_spec.TMNF_OBS_SPEC for the full list with descriptions and scales.
  Summary:
    [0]  speed_ms          — vehicle speed in m/s
    [1]  lateral_offset_m  — metres from centreline (neg=left, pos=right)
    [2]  vertical_offset_m — metres above (+) / below (-) centreline
    [3]  yaw_error_rad     — track heading minus car heading, [-π, π] (pos = car points right of track)
    [4]  pitch_rad         — nose-up/down rotation
    [5]  roll_rad          — tilt left/right
    [6]  track_progress    — fraction of track completed, [0, 1]
    [7]  turning_rate      — current steering angle reported by the game
    [8–11] wheel_N_contact — 1.0 if wheel has ground contact, else 0.0
    [12–14] angular_vel_N  — angular velocity components (rad/s)
    [15+] lookahead_N      — (lateral_offset_m, heading_change_rad) per lookahead waypoint;
                             3 waypoints (6 floats) by default, configurable via
                             lookahead_steps / training_params.yaml's n_lookahead_points +
                             lookahead_step_spacing (issue #493)
    [after lookahead] lidar_i — LIDAR wall distances ~[0,1] (only if n_lidar_rays > 0)

Action space
------------
  Box([-1, 0, 0], [1, 1, 1], shape=(3,), dtype=float32)
    [0] steer  — steering input in [-1, 1]  (maps to [-65536, 65536] in-game)
    [1] accel  — throttle; thresholded at 0.5 → bool
    [2] brake  — braking;  thresholded at 0.5 → bool
  accel and brake are independent: both can be 1 simultaneously (a common tactic).

Episode lifecycle
-----------------
  reset() → respawn car → brake to stop → return initial obs
  step()  → set action, wait for next game tick, compute reward
  Terminated when: the lap is finished (RLClient, "Finish handling")
               or: |lateral_offset| or the distance past the centreline's end > crash_threshold_m  (crashed)
               or: the episode's best track_progress hasn't been raised for
                   no_progress_patience_ticks consecutive game ticks
                   (opt-in, issues #492 and #613; 0 = disabled)
  Truncated  when: elapsed race time > max_episode_time_s
               or: the race clock stops advancing for _STALL_TIMEOUT_S
                   wall-clock seconds (hang guard, "watchdog")

Time
----
Episode time is the game's race clock, never wall-clock time, so it does not
depend on the game speed.  The start countdown (negative race time) does not
count.  The clock restarts on every respawn: the time limit and
info["elapsed_s"] sum over the episode's laps, while the reward's finish-time
term gets the finished lap's own time (what par_time_s means).

Notes on threading
------------------
  TMInterface calls on_run_step() on its own thread.
  The RL training loop runs on the calling thread.
  A daemon keepalive thread keeps iface.running alive.
  See games/tmnf/clients/rl_client.py for the synchronisation details.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from games.tmnf.lidar import LidarSensor

logger = logging.getLogger(__name__)

import numpy as np
from gymnasium import spaces
from tminterface.interface import TMInterface

from framework.base_env import BaseGameEnv
from framework.version import code_version
from games.tmnf.best_lap import BestLapTracker
from games.tmnf.clients.rl_client import RLClient, StepState, game_inputs
from games.tmnf.constants import STEER_SCALE
from games.tmnf.curiosity import make_curiosity
from games.tmnf.obs_spec import LOOKAHEAD_STEPS, build_tmnf_obs_spec_from_steps
from games.tmnf.recording import EpisodeRecord, EpisodeWriter, RaceRecorder, RecordingConfig
from games.tmnf.reward import RewardCalculator, RewardConfig

_DEFAULT_REWARD_CONFIG = os.path.join(os.path.dirname(__file__), "config", "reward_config.yaml")
_DEFAULT_CENTERLINE = os.path.join(os.path.dirname(__file__), "tracks", "a03.npy")

# Wall-clock seconds without the race clock advancing before the episode is
# truncated.  Only a hang guard; the episode limit itself is race time.
_STALL_TIMEOUT_S = 60.0

# How far along the centerline (metres) the car must pass the episode's best to
# count as progress for no_progress_patience_ticks.
_NO_PROGRESS_MARGIN_M = 0.77


class TMNFEnv(BaseGameEnv):
    """
    Gymnasium environment for TMNF reinforcement learning.

    Parameters
    ----------
    centerline_file:
        Path to the .npy centreline file.  Defaults to the shipped A03 file,
        games/tmnf/tracks/a03.npy.
    speed:
        Game speed multiplier passed to TMInterface (e.g. 10.0 = 10× speed).
    reward_config:
        RewardConfig instance.  If None, loaded from games/tmnf/config/reward_config.yaml.
    max_episode_time_s:
        Race-clock seconds, summed over respawned laps, before the episode is
        truncated.
    """

    metadata = {"render_modes": []}

    # probe_s is used as-is, not divided by the game speed (framework/training.py).
    time_limit_in_game_seconds = True

    # Fastest lap of the current episode in race-clock seconds (issue #560).
    _best_lap_time_s: float | None = None

    # Episode recording (issue #561); off unless __init__ is given a writer.
    _episode_writer: EpisodeWriter | None = None
    # The fastest lap on disk (issue #723); off unless __init__ is given a tracker.
    _best_lap: BestLapTracker | None = None
    _ep_reward: float = 0.0

    def __init__(
        self,
        centerline_file: str = _DEFAULT_CENTERLINE,
        speed: float = 10.0,
        reward_config: RewardConfig | None = None,
        max_episode_time_s: float = 120.0,
        n_lidar_rays: int = 0,
        auto_respawn_on_finish: bool = True,
        action_window_ticks: int = 1,
        decision_offset_pct: float = 0.75,
        lookahead_steps: list[int] | None = None,
        episode_writer: EpisodeWriter | None = None,
        best_lap: BestLapTracker | None = None,
    ) -> None:
        super().__init__()

        self._episode_writer = episode_writer
        self._best_lap = best_lap
        self._speed = speed

        self._reward_config = reward_config or RewardConfig.from_yaml(_DEFAULT_REWARD_CONFIG)
        self._max_episode_time_s = max_episode_time_s
        self._auto_respawn_on_finish = auto_respawn_on_finish
        self._action_window_ticks = action_window_ticks

        # Optional LIDAR sensor (screenshot-based wall distances)
        if n_lidar_rays > 0:
            from games.tmnf.lidar import LidarSensor

            self._lidar: LidarSensor | None = LidarSensor(n_lidar_rays)
        else:
            self._lidar = None

        # Resolve the lookahead schedule once so obs_dim, the observation
        # space, and the RLClient/StateData wiring all agree (issue #493).
        self._lookahead_steps = lookahead_steps if lookahead_steps is not None else list(LOOKAHEAD_STEPS)
        base_obs_dim = build_tmnf_obs_spec_from_steps(self._lookahead_steps).dim
        obs_dim = base_obs_dim + n_lidar_rays
        self._obs_scales = build_tmnf_obs_spec_from_steps(self._lookahead_steps).with_lidar(n_lidar_rays).scales

        # Optional curiosity module (issue #24).  Off unless curiosity_type is set.
        cfg = self._reward_config
        curiosity = (
            make_curiosity(
                cfg.curiosity_type,
                obs_dim=obs_dim,
                action_dim=3,  # [steer, accel, brake]
                feature_dim=cfg.curiosity_feature_dim,
                hidden_size=cfg.curiosity_hidden_size,
                lr=cfg.curiosity_lr,
                beta=cfg.curiosity_beta,
                seed=cfg.curiosity_seed,
            )
            if cfg.curiosity_weight != 0.0
            else None
        )
        self._reward_calc = RewardCalculator(self._reward_config, curiosity=curiosity)
        # Observation: unbounded (SB3's VecNormalize can normalise online)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        # Action: [steer ∈ [-1,1], accel ∈ {0,1}, brake ∈ {0,1}]
        # accel and brake are continuous [0,1] inputs thresholded at 0.5;
        # both can be 1 simultaneously.
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Set up TMInterface
        self._client = RLClient(
            centerline_file,
            speed=speed,
            auto_respawn_on_finish=auto_respawn_on_finish,
            action_window_ticks=action_window_ticks,
            lookahead_steps=self._lookahead_steps,
            decision_offset_pct=decision_offset_pct,
            recorder=(RaceRecorder(episode_writer.config.trace_every_ticks) if episode_writer is not None else None),
            capture_laps=best_lap is not None,
        )
        self._iface = TMInterface()

        # The keepalive thread owns register() so the message-pump is already
        # running when the game sends S_ON_REGISTERED.  Calling register() on the
        # main thread first and then starting the pump is the race condition that
        # causes the 2000 ms timeout.
        self._keepalive = threading.Thread(target=self._run_iface_loop, daemon=True)
        self._keepalive.start()

        logger.info("Waiting for TMInterface connection...")
        if not self._client.wait_registered(timeout=15.0):
            raise RuntimeError("TMInterface did not connect within 15 s — is the game running?")
        logger.info("Connected.")

        # Episode tracking
        self._prev_state = None
        self._prev_obs: np.ndarray | None = None
        self._elapsed_s: float = 0.0  # race seconds this episode
        self._prior_laps_s: float = 0.0  # race seconds of earlier laps
        self._race_clock_ms: int = 0  # last race time seen in the current lap
        self._clock_moved_s: float = 0.0  # time.monotonic() when it last changed
        self._stale_ms: int = 0  # previous race's time still showing (see _start_race_clock)
        self._last_step: StepState | None = None
        self._laps_completed: int = 0

        # Skip-event telemetry — reset each episode, printed at episode end.
        self._ep_rl_steps: int = 0  # env.step() calls this episode
        self._ep_total_ticks: int = 0  # game ticks covered (≥ rl_steps)
        self._ep_max_window_ticks: int = 0  # worst single-step ticks_this_step
        self._ep_max_overrun_ticks: int = 0  # worst overrun beyond action_window_ticks
        self._total_rl_steps: int = 0  # lifetime step counter (for periodic log)

        # Per-episode reward component totals (Option C: reward decomposition).
        self._ep_reward_components: dict[str, float] = {}
        # Per-episode lateral offset accumulator (for mean |lateral_offset|).
        self._ep_lateral_sum: float = 0.0
        self._ep_lateral_count: int = 0
        # Grace-period crash termination (issues #492, #613): the episode's best
        # track_progress and the game ticks since it was last raised.
        self._best_progress: float | None = None
        self._ticks_since_progress: int = 0

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        self._client.request_respawn()
        init_step = self._client.wait_episode_ready()

        self._prev_state = init_step.state_data
        self._elapsed_s = 0.0
        self._prior_laps_s = 0.0
        self._start_race_clock(init_step.race_time_ms)
        self._last_step = init_step
        self._laps_completed = 0
        self._best_lap_time_s = None
        self._ep_rl_steps = 0
        self._ep_total_ticks = 0
        self._ep_max_skip = 0
        self._ep_reward_components = {}
        self._ep_lateral_sum = 0.0
        self._ep_lateral_count = 0
        self._ep_max_window_ticks = 0
        self._ep_max_overrun_ticks = 0
        self._best_progress = init_step.state_data.track_progress
        self._ticks_since_progress = 0
        self._ep_reward = 0.0

        obs = self._build_obs(init_step)
        self._prev_obs = obs
        self._reward_calc.reset()
        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._client.set_action(action)
        step = self._client.get_step_state(timeout=_STALL_TIMEOUT_S)
        hung = step is None
        if step is None:
            # No state from the game at all: close the episode on the last one.
            assert self._last_step is not None
            step = dataclasses.replace(
                self._last_step, ticks_this_step=0, finished=False, done=False, finish_time_ms=None
            )
        self._last_step = step

        data = step.state_data
        finished = step.finished  # the client decides: track progress alone does not end a lap
        # The end of the centreline is an edge like its sides (issue #632).
        limit_m = self._reward_config.crash_threshold_m
        off_side = data.lateral_offset is not None and abs(data.lateral_offset) > limit_m
        crashed = off_side or data.past_end_m > limit_m
        self._track_race_clock(step.race_time_ms)
        lap_s = max(0, step.race_time_ms - self._stale_ms) / 1000.0
        self._elapsed_s = self._prior_laps_s + lap_s
        hung = hung or time.monotonic() - self._clock_moved_s > _STALL_TIMEOUT_S
        # The lap ends on the game's finish time, which can be before this state.
        finish_ms = getattr(step, "finish_time_ms", None)
        if not isinstance(finish_ms, int):
            finish_ms = step.race_time_ms
        finish_lap_s = max(0, finish_ms - self._stale_ms) / 1000.0
        if finished:
            self._note_finish(finish_ms)
        if self._best_lap is not None:
            self._best_lap.step()
            if finished:
                lap = self._client.take_finished_lap()
                if lap is not None:
                    self._best_lap.offer(lap)

        # --- skip-event telemetry ---
        n = step.ticks_this_step
        self._ep_rl_steps += 1
        self._ep_total_ticks += n
        self._total_rl_steps += 1
        if n > self._ep_max_window_ticks:
            self._ep_max_window_ticks = n
        overrun = max(0, n - self._action_window_ticks)
        if overrun > self._ep_max_overrun_ticks:
            self._ep_max_overrun_ticks = overrun

        # --- grace-period crash termination (issue #492) ---
        # Opt-in: a no-op when no_progress_patience_ticks == 0 (default).
        # Only a new best counts, so rocking back and forth does not (issue #613).
        no_progress = False
        if self._reward_config.no_progress_patience_ticks > 0:
            progress = data.track_progress
            if self._best_progress is None:
                self._best_progress = progress
            # track_progress is a fraction of the centerline's length.
            margin = _NO_PROGRESS_MARGIN_M / self._client.centerline.length_m
            if progress is not None and progress > self._best_progress + margin:
                self._best_progress = progress
                self._ticks_since_progress = 0
            else:
                self._ticks_since_progress += n
            no_progress = (
                self._ep_total_ticks >= self._reward_config.no_progress_min_ticks
                and self._ticks_since_progress >= self._reward_config.no_progress_patience_ticks
            )

        accelerating = bool(float(action[1]) >= 0.5)
        lidar_rays = self._lidar.get_distances() if self._lidar is not None else None

        # Build the next obs first so the curiosity module sees (s, a, s').
        # Pass the already-sampled lidar_rays so the LIDAR is captured only once
        # per step (avoids a second screenshot and ensures reward + obs agree).
        curr_obs = self._build_obs(step, lidar_rays=lidar_rays)

        reward_info = {"accelerating": accelerating, "lidar_rays": lidar_rays}
        if self._reward_calc.curiosity is not None:
            # Curiosity trains on scaled observations: on raw values (metre
            # offsets reach tens of metres) its networks diverge to NaN.
            reward_info["prev_obs"] = None if self._prev_obs is None else self._prev_obs / self._obs_scales
            reward_info["curr_obs"] = curr_obs / self._obs_scales
            reward_info["action"] = action

        reward, step_components = self._reward_calc.compute_with_components(
            prev_state=self._prev_state,
            curr_state=data,
            finished=finished,
            elapsed_s=finish_lap_s if finished else lap_s,  # par_time_s is a lap time
            info=reward_info,
            n_ticks=step.ticks_this_step,
        )

        self._ep_reward += reward

        # Accumulate per-component totals and lateral offset for this episode.
        for k, v in step_components.items():
            self._ep_reward_components[k] = self._ep_reward_components.get(k, 0.0) + v
        if data.lateral_offset is not None:
            self._ep_lateral_sum += abs(data.lateral_offset)
            self._ep_lateral_count += 1

        time_over = self._elapsed_s > self._max_episode_time_s

        # Auto-respawn on finish: the game thread has already queued a respawn;
        # wait for the car to stop at the new spawn, then continue the episode.
        if finished and self._auto_respawn_on_finish and not time_over:
            self._laps_completed += 1
            logger.info(
                "[TMNFEnv] finish detected (step.finished=%s progress=%.4f) — calling wait_episode_ready for lap %d",
                step.finished,
                data.track_progress or 0.0,
                self._laps_completed,
            )
            init_step = self._client.wait_episode_ready()
            self._prior_laps_s += lap_s
            self._start_race_clock(init_step.race_time_ms)
            self._last_step = init_step
            self._prev_state = init_step.state_data
            # The new lap starts from the spawn again.
            self._best_progress = init_step.state_data.track_progress
            self._ticks_since_progress = 0
            obs = self._build_obs(init_step)
            self._prev_obs = obs
            mean_lat_lap = self._ep_lateral_sum / self._ep_lateral_count if self._ep_lateral_count > 0 else None
            info = {
                "track_progress": 0.0,
                "lateral_offset": 0.0,
                "finished": True,
                "laps_completed": self._laps_completed,
                "elapsed_s": self._elapsed_s,
                "finish_time_s": self._best_lap_time_s,
                **self._finish_time_source(),
                **self._trace_info(init_step, action),
                "pos_x": init_step.state_data.position.x,
                "pos_z": init_step.state_data.position.z,
                "speed_ms": init_step.state_data.velocity.magnitude(),
                "termination_reason": None,  # episode continues after lap
                # Cumulative task metrics up to this lap completion.
                "mean_abs_lateral_offset": mean_lat_lap,
                "episode_reward_components": dict(self._ep_reward_components),
            }
            return obs, reward, False, False, info

        terminated = finished or crashed or no_progress
        # step.done signals a hard crash (>50 m off, handled by client safety net)
        truncated = (step.done and not terminated) or time_over or (hung and not terminated)
        if hung:
            logger.warning("[TMNFEnv] race clock stalled for %.0fs — is the game frozen?", _STALL_TIMEOUT_S)

        if finished or terminated or truncated:
            logger.debug(
                "[TMNFEnv] episode end: finished=%s crashed=%s no_progress=%s time_over=%s "
                "terminated=%s truncated=%s progress=%.4f elapsed=%.1fs",
                finished,
                crashed,
                no_progress,
                time_over,
                terminated,
                truncated,
                data.track_progress or 0.0,
                self._elapsed_s,
            )

        if finished:
            termination_reason: str | None = "finish"
        elif crashed:
            termination_reason = "crash"
        elif no_progress:
            termination_reason = "no_progress"
        elif step.done and not terminated:
            termination_reason = "hard_crash"
        elif time_over:
            termination_reason = "timeout"
        elif hung:
            termination_reason = "watchdog"
        else:
            termination_reason = None

        if terminated or truncated:
            self._log_skip_stats()
            if self._best_lap is not None:
                self._best_lap.end_episode()
            if self._episode_writer is not None:
                self._record_episode(step, termination_reason)

        self._prev_state = data
        obs = curr_obs
        self._prev_obs = obs
        mean_lat = self._ep_lateral_sum / self._ep_lateral_count if self._ep_lateral_count > 0 else None
        task_metrics: dict[str, str] = {
            "progress": f"{100.0 * (data.track_progress or 0.0):.1f}%",
        }
        if mean_lat is not None:
            task_metrics["mean_lateral"] = f"{mean_lat:.2f}m"
        if finished:
            task_metrics["finish_time"] = f"{finish_lap_s:.1f}s"
        info = {
            "track_progress": data.track_progress or 0.0,
            "lateral_offset": data.lateral_offset or 0.0,
            "finished": finished,
            "laps_completed": self._laps_completed,
            "elapsed_s": self._elapsed_s,
            "finish_time_s": self._best_lap_time_s,
            **self._finish_time_source(),
            **self._trace_info(step, action),
            "pos_x": data.position.x,
            "pos_z": data.position.z,
            "speed_ms": data.velocity.magnitude(),
            # Skip stats also surfaced in info so callers can aggregate them.
            "ticks_this_step": n,
            "ep_rl_steps": self._ep_rl_steps,
            "ep_total_ticks": self._ep_total_ticks,
            "ep_skipped_ticks": self._ep_total_ticks - self._ep_rl_steps,
            "ep_max_window_ticks": self._ep_max_window_ticks,
            "ep_max_overrun_ticks": self._ep_max_overrun_ticks,
            "ep_max_skip": self._ep_max_window_ticks,  # back-compat alias
            "termination_reason": termination_reason,
            # Config-independent task metrics (Option A).
            "mean_abs_lateral_offset": mean_lat,
            # Per-component reward totals for this episode (Option C).
            "episode_reward_components": dict(self._ep_reward_components),
            # Generic task-metric display dict consumed by framework logging.
            "episode_task_metrics": task_metrics,
        }

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._client.stop()
        self._iface.close()

    def hold_saved_artifacts(self, held: bool) -> None:
        if self._best_lap is not None:
            self._best_lap.hold(held)

    # ------------------------------------------------------------------
    # BaseGameEnv episode-time API
    # ------------------------------------------------------------------

    def get_episode_time_limit(self) -> float:
        return self._max_episode_time_s

    def set_episode_time_limit(self, seconds: float) -> None:
        self._max_episode_time_s = seconds

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _start_race_clock(self, race_time_ms: int) -> None:
        """Start following the clock from the first state after a respawn.

        give_up() can take effect a few ticks late, leaving the previous race's
        time on the first states.  A new race starts at or below zero, so a
        positive value is treated as such a leftover: time counts from it until
        the clock goes back.
        """
        self._race_clock_ms = self._stale_ms = max(0, race_time_ms)
        self._clock_moved_s = time.monotonic()

    def _track_race_clock(self, race_time_ms: int) -> None:
        """Follow the race clock, banking the old lap's time when it restarts."""
        if race_time_ms < self._race_clock_ms:
            if self._stale_ms:
                self._stale_ms = 0  # the respawn took effect: nothing to bank
            else:
                self._prior_laps_s += max(0, self._race_clock_ms) / 1000.0
        if race_time_ms != self._race_clock_ms:
            self._race_clock_ms = race_time_ms
            self._clock_moved_s = time.monotonic()

    def _finish_time_source(self) -> dict:
        """Marks ``finish_time_s`` as the game's own time (older saves used 98% progress)."""
        return {} if self._best_lap_time_s is None else {"finish_time_source": "game"}

    def _note_finish(self, race_time_ms: int) -> None:
        """Keep the fastest lap time; the race clock restarts on every respawn."""
        if race_time_ms > 0:
            lap_s = race_time_ms / 1000.0
            if self._best_lap_time_s is None or lap_s < self._best_lap_time_s:
                self._best_lap_time_s = lap_s

    @staticmethod
    def _trace_info(step: StepState, action: np.ndarray) -> dict:
        """The sample's race time and the inputs the game is driven with (issue #723).

        ``applied_inputs`` is ``(accel, brake, steer)`` with accel and brake 0 or 1
        and steer in [-1, 1].  *action* stands in when the state does not say.
        """
        inputs = step.inputs if isinstance(step.inputs, tuple) else game_inputs(action)
        accel, brake, steer = inputs
        info: dict = {"applied_inputs": (int(accel), int(brake), round(steer / STEER_SCALE, 2))}
        if isinstance(step.race_time_ms, int):
            info["race_time_ms"] = step.race_time_ms
        return info

    def _record_episode(self, step: StepState, termination_reason: str | None) -> None:
        """Hand the finished episode to the writer (issue #561)."""
        assert self._episode_writer is not None and self._client.recorder is not None
        races, dropped = self._client.recorder.snapshot(step.race_id, step.race_time_ms)
        times = [r.finish_time_ms for r in races if r.finish_time_ms is not None]
        record = EpisodeRecord(
            episode=0,  # assigned by the writer, as are env_step and episode_steps
            env_step=0,
            episode_steps=0,
            reward=float(self._ep_reward),
            progress=float(step.state_data.track_progress or 0.0),
            finish_time_ms=min(times) if times else None,
            termination_reason=termination_reason,
            track=self._reward_config.track_name,
            code_version=code_version(),
            game_speed=float(self._speed),
            action_window_ticks=self._action_window_ticks,
            races=races,
            dropped_races=dropped,
        )
        self._episode_writer.add(record, self._ep_rl_steps)

    def _log_skip_stats(self) -> None:
        """Print a per-episode skip-event summary."""
        skipped = self._ep_total_ticks - self._ep_rl_steps
        avg = self._ep_total_ticks / self._ep_rl_steps if self._ep_rl_steps else 0.0
        logger.debug(
            "[skip] ep_step %d | rl_steps=%d  game_ticks=%d  skipped=%d  avg=%.2f  "
            "max_window=%d  max_overrun=%d  window_size=%d",
            self._total_rl_steps,
            self._ep_rl_steps,
            self._ep_total_ticks,
            skipped,
            avg,
            self._ep_max_window_ticks,
            self._ep_max_overrun_ticks,
            self._action_window_ticks,
        )

    def _build_obs(
        self,
        step: StepState,
        lidar_rays: np.ndarray | None = None,
    ) -> np.ndarray:  # type: ignore[override]
        d = step.state_data
        # [15-20] interleaved lookahead: lat10, yaw10, lat25, yaw25, lat50, yaw50
        lookahead_vals = [v for lat, yaw in d.lookahead for v in (lat, yaw)]
        state = np.array(
            [
                d.velocity.magnitude(),  # [0] speed m/s
                d.lateral_offset or 0.0,  # [1] lateral offset m
                d.vertical_offset or 0.0,  # [2] vertical offset m
                step.yaw_error,  # [3] heading error rad
                d.rotation.pitch(),  # [4] pitch rad
                d.rotation.roll(),  # [5] roll rad
                d.track_progress or 0.0,  # [6] progress 0-1
                d.turning_rate,  # [7] turning rate
                float(d.wheels[0].contact),  # [8-11] wheel contacts
                float(d.wheels[1].contact),
                float(d.wheels[2].contact),
                float(d.wheels[3].contact),
                d.angular_velocity.x,  # [12-14] angular vel
                d.angular_velocity.y,
                d.angular_velocity.z,
                *lookahead_vals,  # [15-20] lookahead
            ],
            dtype=np.float32,
        )
        if self._lidar is not None:
            rays = lidar_rays if lidar_rays is not None else self._lidar.get_distances()
            state = np.concatenate([state, rays])
        return state

    def _run_iface_loop(self) -> None:
        """Keepalive thread: owns register() so the message pump is live before
        the game sends S_ON_REGISTERED, eliminating the 2000 ms timeout race."""
        self._iface.register(self._client)
        while self._iface.running:
            time.sleep(0.001)


def make_env(
    experiment_dir: str | Path,
    speed: float = 10.0,
    in_game_episode_s: float = 20.0,
    n_lidar_rays: int = 0,
    action_window_ticks: int = 1,
    decision_offset_pct: float = 0.75,
    lookahead_steps: list[int] | None = None,
    recording: RecordingConfig | None = None,
    recording_root: str | Path | None = None,
    track_best_lap: bool = True,
    reward_config_file: str | Path | None = None,
) -> TMNFEnv:
    """
    Factory that wires up a TMNFEnv from an experiment directory.

    Loads *reward_config_file*, by default reward_config.yaml in *experiment_dir*.  *in_game_episode_s* is the
    episode limit in race seconds, whatever *speed* is.
    The centerline path is read from reward_config.centerline_path so that
    different experiments can target different tracks without touching source code.
    *lookahead_steps* (issue #493), when given, overrides the legacy 3-point
    lookahead schedule; see games.tmnf.obs_spec.build_lookahead_steps().
    *recording* (issue #561) records episodes under *recording_root*, by default *experiment_dir*.
    *track_best_lap* (issue #723) keeps the fastest finished lap there too.
    """
    experiment_dir = Path(experiment_dir)
    reward_config = RewardConfig.from_yaml(str(reward_config_file or experiment_dir / "reward_config.yaml"))
    best_lap = None
    if track_best_lap:
        best_lap = BestLapTracker(
            recording_root or experiment_dir,
            meta={
                "track": reward_config.track_name,
                "code_version": code_version(),
                "game_speed": float(speed),
                "action_window_ticks": action_window_ticks,
            },
        )
    return TMNFEnv(
        best_lap=best_lap,
        centerline_file=reward_config.centerline_path,
        speed=speed,
        reward_config=reward_config,
        max_episode_time_s=in_game_episode_s,
        n_lidar_rays=n_lidar_rays,
        action_window_ticks=action_window_ticks,
        decision_offset_pct=decision_offset_pct,
        lookahead_steps=lookahead_steps,
        episode_writer=(EpisodeWriter(recording_root or experiment_dir, recording) if recording is not None else None),
    )
