"""Rocket League Gymnasium environment.

Wraps RLGym 1.2.0 (``rlgym``), which hooks into Rocket League via Bakkesmod.
RLGym 2.x has no ``rlgym.make`` and does not work.  Not verified against the
game.

Requirements
------------
- Rocket League (Steam or Epic Games, Windows only).
- Bakkesmod + RLGym plugin — follow the install guide in
  ``games/rocket_league/README.md``.
- Python package ``rlgym==1.2.0``; see the README for how to install it.

If ``rlgym`` is not installed, importing this module raises ``ImportError``
with setup guidance.

Observation
-----------
142 raw float32 values — see ``games.rocket_league.obs_spec`` for the full spec
and ``games.rocket_league.obs_builder`` for how they are built.  One car, no
opponents: the teammate and opponent features are zero.

Action
------
Box([-1,-1,-1,-1,-1, 0, 0, 0], [1,1,1,1,1,1,1,1], dtype=float32)
  [0] throttle, [1] steer, [2] pitch, [3] yaw, [4] roll,
  [5] jump, [6] boost, [7] handbrake
``step`` also takes the 12 policy heads of ``games.rocket_league.actions``.

Episode termination
-------------------
- *Goal* — RLGym's ``GoalScoredCondition``; which side scored is read from the
  score in ``info["state"]``.
- *Timeout* — ``elapsed_s >= max_episode_time_s``, in game time
  (``tick_skip`` physics ticks at 120 Hz per step).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

# Optional dependency — fails loudly if not installed.
try:
    import rlgym

    _RLGYM_AVAILABLE = True
except ImportError as _exc:
    raise ImportError(
        "rlgym is not installed.  Install the Rocket League gym with:\n"
        "    pip install --no-deps rlgym==1.2.0\n"
        "Rocket League (commercial, Windows) + Bakkesmod must also be installed.\n"
        "See games/rocket_league/README.md for full setup instructions."
    ) from _exc

from gymnasium import spaces

from framework.base_env import BaseGameEnv
from games.rocket_league.actions import decode_action
from games.rocket_league.obs_builder import RocketLeagueObsBuilder
from games.rocket_league.obs_spec import BASE_OBS_DIM, OBS_NAMES

# Feature indices used by the per-episode stats accumulator.
_BOOST_IDX = OBS_NAMES.index("boost_amount")
_DIST_TO_BALL_IDX = OBS_NAMES.index("dist_to_ball")
_CAR_X_IDX = OBS_NAMES.index("car_pos_x")
_CAR_Y_IDX = OBS_NAMES.index("car_pos_y")

# Fixed-size car-position occupancy grid (rows = field Y, cols = field X) over
# the standard arena's half-extents (UU).  80 ints, reset every episode.
_HEATMAP_ROWS = 10
_HEATMAP_COLS = 8
_FIELD_HALF_X = 4096.0
_FIELD_HALF_Y = 5120.0
from games.rocket_league.reward import RocketLeagueRewardCalculator, RocketLeagueRewardConfig

logger = logging.getLogger(__name__)

_PHYSICS_HZ = 120.0  # Rocket League physics ticks per second of game time


class RocketLeagueEnv(BaseGameEnv):
    """Gymnasium environment wrapping Rocket League via RLGym.

    Parameters
    ----------
    reward_config :
        ``RocketLeagueRewardConfig`` instance.  If *None*, uses defaults.
    max_episode_time_s :
        Seconds of game time before the episode is truncated.
    tick_skip :
        Number of physics frames to advance per ``step()`` call (default 8,
        matching the RLGym default).  Affects observation granularity and
        effective APM.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        reward_config: RocketLeagueRewardConfig | None = None,
        max_episode_time_s: float = 300.0,
        tick_skip: int = 8,
    ) -> None:
        super().__init__()

        self._reward_config = reward_config or RocketLeagueRewardConfig()
        self._max_episode_time_s = max_episode_time_s
        self._tick_skip = tick_skip
        self._reward_calc = RocketLeagueRewardCalculator(self._reward_config)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(BASE_OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # One car and no opponents: the framework drives a single agent.  Only
        # the goal condition is RLGym's; the time limit is applied in step().
        from rlgym.utils.terminal_conditions.common_conditions import GoalScoredCondition

        self._env = rlgym.make(
            tick_skip=tick_skip,
            team_size=1,
            spawn_opponents=False,
            obs_builder=RocketLeagueObsBuilder(),
            terminal_conditions=[GoalScoredCondition()],
        )

        self._elapsed_s: float = 0.0
        self._step_count: int = 0
        self._score: tuple[int, int] = (0, 0)  # (own, opposing)
        # Per-episode running sums for episode_obs_averages (bounded: fixed
        # key set, scalar sums only; cleared on every reset()).
        self._ep_obs_sums: dict[str, float] = {}
        self._ep_obs_steps: int = 0
        self._ep_ball_touches: int = 0
        # Bounded (fixed shape) car-position occupancy grid; cleared on reset().
        self._ep_xy_hist: np.ndarray = np.zeros((_HEATMAP_ROWS, _HEATMAP_COLS), dtype=np.int64)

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

        raw_obs, info = self._env.reset(return_info=True)
        obs = self._parse_obs(raw_obs)
        self._score = self._own_score(info["state"])

        self._elapsed_s = 0.0
        self._step_count = 0
        self._reward_calc.reset()
        self._ep_obs_sums = {}
        self._ep_obs_steps = 0
        self._ep_ball_touches = 0
        self._ep_xy_hist = np.zeros((_HEATMAP_ROWS, _HEATMAP_COLS), dtype=np.int64)

        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.array(decode_action(action), dtype=np.float32)
        # RLGym's DefaultAction presses a button for any value above 0.
        action[5:] = action[5:] > 0.5

        raw_obs, _rlgym_reward, done, rlgym_info = self._env.step(action)
        obs = self._parse_obs(raw_obs)

        self._step_count += 1
        self._elapsed_s = self._step_count * self._tick_skip / _PHYSICS_HZ

        state = rlgym_info["state"]
        score = self._own_score(state)
        goal_scored = score[0] > self._score[0]
        goal_conceded = score[1] > self._score[1]
        self._score = score
        ball_touched = any(bool(player.ball_touched) for player in state.players)
        boosting = bool(action[6])
        vel_towards_ball = self._compute_vel_towards_ball(obs)

        terminated = bool(done)
        truncated = bool(not terminated and self._elapsed_s >= self._max_episode_time_s)

        termination_reason: str | None = None
        if goal_scored:
            termination_reason = "goal_scored"
        elif goal_conceded:
            termination_reason = "goal_conceded"
        elif terminated:
            termination_reason = "done"
        elif truncated:
            termination_reason = "timeout"

        info: dict[str, Any] = {
            "vel_towards_ball": vel_towards_ball,
            "boosting": boosting,
            "ball_touched": ball_touched,
            "goal_scored": goal_scored,
            "goal_conceded": goal_conceded,
            "elapsed_s": self._elapsed_s,
            "termination_reason": termination_reason,
        }

        reward = self._reward_calc.compute(
            prev_state=None,
            curr_state=None,
            finished=terminated or truncated,
            elapsed_s=self._elapsed_s,
            info=info,
        )

        self._accumulate_episode_stats(obs, vel_towards_ball, ball_touched)
        if (terminated or truncated) and self._ep_obs_steps > 0:
            averages = {k: v / self._ep_obs_steps for k, v in self._ep_obs_sums.items()}
            averages["ball_touches"] = float(self._ep_ball_touches)
            info["episode_obs_averages"] = averages
            info["episode_xy_hist"] = self._ep_xy_hist.tolist()

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._env.close()

    def _accumulate_episode_stats(self, obs_row: np.ndarray, vel_towards_ball: float, ball_touched: bool) -> None:
        """Accumulate the per-episode sums behind episode_obs_averages.

        ``boost_amount`` and ``dist_to_ball`` come from the observation;
        ``ball_touches`` counts the steps in which the car touched the ball.
        """
        samples = {
            "boost_amount": float(obs_row[_BOOST_IDX]),
            "dist_to_ball": float(obs_row[_DIST_TO_BALL_IDX]),
            "vel_towards_ball": float(vel_towards_ball),
        }
        col = int((float(obs_row[_CAR_X_IDX]) / _FIELD_HALF_X + 1.0) * 0.5 * _HEATMAP_COLS)
        row = int((float(obs_row[_CAR_Y_IDX]) / _FIELD_HALF_Y + 1.0) * 0.5 * _HEATMAP_ROWS)
        self._ep_xy_hist[min(max(row, 0), _HEATMAP_ROWS - 1), min(max(col, 0), _HEATMAP_COLS - 1)] += 1
        for key, val in samples.items():
            self._ep_obs_sums[key] = self._ep_obs_sums.get(key, 0.0) + val
        self._ep_obs_steps += 1
        if ball_touched:
            self._ep_ball_touches += 1

    # ------------------------------------------------------------------
    # BaseGameEnv abstract method
    # ------------------------------------------------------------------

    def _build_obs(self, step: Any) -> np.ndarray:
        return np.zeros(BASE_OBS_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    # Episode time limit hooks
    # ------------------------------------------------------------------

    def get_episode_time_limit(self) -> float:
        return self._max_episode_time_s

    def set_episode_time_limit(self, seconds: float) -> None:
        self._max_episode_time_s = seconds

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_obs(self, raw_obs: Any) -> np.ndarray:
        """Check that RLGym returned one observation in the spec's layout."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        if obs.shape != (BASE_OBS_DIM,):
            raise ValueError(f"RLGym returned an observation of shape {obs.shape}, expected ({BASE_OBS_DIM},)")
        return obs

    def _own_score(self, state: Any) -> tuple[int, int]:
        """(own, opposing) match score from a ``GameState``."""
        orange = state.players[0].team_num == 1
        scores = (int(state.blue_score), int(state.orange_score))
        return scores[::-1] if orange else scores

    def _compute_vel_towards_ball(self, obs: np.ndarray) -> float:
        """Return the car's velocity component directed towards the ball (UU/s)."""
        # car velocity: indices 3–5
        car_vel = obs[3:6]
        # relative ball pos: indices 117–119 (already ball_pos - car_pos)
        rel_ball = obs[117:120]
        dist = float(np.linalg.norm(rel_ball))
        if dist < 1e-6:
            return 0.0
        ball_dir = rel_ball / dist
        return float(np.dot(car_vel, ball_dir))


def make_env(
    experiment_dir: str | Path,
    max_episode_time_s: float = 300.0,
    tick_skip: int = 8,
) -> RocketLeagueEnv:
    """Factory that wires up a ``RocketLeagueEnv`` from an experiment directory.

    Loads ``reward_config.yaml`` from *experiment_dir* if it exists.
    """
    experiment_dir = Path(experiment_dir)
    reward_cfg_path = experiment_dir / "reward_config.yaml"
    if reward_cfg_path.exists():
        reward_config = RocketLeagueRewardConfig.from_yaml(str(reward_cfg_path))
    else:
        reward_config = RocketLeagueRewardConfig()
    return RocketLeagueEnv(
        reward_config=reward_config,
        max_episode_time_s=max_episode_time_s,
        tick_skip=int(tick_skip),
    )
