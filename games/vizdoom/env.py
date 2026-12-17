"""ViZDoom Gymnasium environment (pixel observations).

Wraps :class:`vizdoom.DoomGame` running headless (no window, ``GRAY8`` screen
buffer at 160×120) and exposes::

    observation = {"flat": float32 (1 + n_game_variables,),
                   "spatial": float32 (frame_stack, frame_height, frame_width)}
    action      = float array whose first element is an index into the
                  button-combination table (see :mod:`games.vizdoom.actions`)

Frames are downsampled by nearest-neighbour sampling and scaled to [0, 1].
Only the last ``frame_stack`` *downsampled* uint8 frames are retained
(``collections.deque(maxlen=frame_stack)``, refilled on every ``reset``), so
memory per env is bounded by ``frame_stack * H * W`` bytes regardless of
episode length or number of episodes.

``import vizdoom`` happens lazily so this module imports on machines without
the package.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces

from framework.base_env import BaseGameEnv
from games.vizdoom.actions import build_button_table, button_name
from games.vizdoom.obs_spec import build_obs_spec
from games.vizdoom.reward import VizDoomRewardCalculator, VizDoomRewardConfig

logger = logging.getLogger(__name__)

DEFAULT_SCENARIO = "basic"

#: Doom's fixed simulation rate (tics per second).
DOOM_TICS_PER_SECOND: float = 35.0

#: Native render size requested from ViZDoom before downsampling.
SOURCE_WIDTH: int = 160
SOURCE_HEIGHT: int = 120


def _import_vizdoom():
    try:
        import vizdoom as vzd  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover — only when vizdoom missing
        raise ImportError(
            "ViZDoom support requires the vizdoom package.  Install with:\n    pip install vizdoom\n"
        ) from exc
    return vzd


def resolve_scenario_path(scenario: str) -> str:
    """Return the ``.cfg`` path for *scenario* (a bundled name such as ``basic`` or a file path)."""
    if os.path.isfile(scenario):
        return scenario
    vzd = _import_vizdoom()
    name = scenario if scenario.endswith(".cfg") else f"{scenario}.cfg"
    path = os.path.join(vzd.scenarios_path, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ViZDoom scenario {scenario!r} not found (looked for {path}).")
    return path


def load_game(scenario: str):
    """Create a :class:`vizdoom.DoomGame` with *scenario*'s config loaded (not initialised)."""
    vzd = _import_vizdoom()
    game = vzd.DoomGame()
    game.load_config(resolve_scenario_path(scenario))
    return game


def scenario_info(scenario: str) -> tuple[list[str], list[str]]:
    """Return ``(button_names, game_variable_names)`` of *scenario* without starting the engine."""
    game = load_game(scenario)
    buttons = [button_name(b, i) for i, b in enumerate(game.get_available_buttons())]
    variables = [str(getattr(v, "name", v)).lower() for v in game.get_available_game_variables()]
    game.close()
    return buttons, variables


class VizDoomEnv(BaseGameEnv):
    """Gymnasium wrapper around a headless ViZDoom scenario.

    Parameters
    ----------
    scenario :
        Bundled scenario name (``"basic"``, ``"defend_the_center"``, …) or path to a ``.cfg``.
    reward_config :
        :class:`VizDoomRewardConfig`; ``None`` uses defaults.
    max_episode_steps :
        Env-step cap (each step advances ``frame_skip`` tics); exceeding it truncates.
    frame_skip :
        Tics advanced per env step.
    frame_width, frame_height :
        Downsampled frame size (must not exceed 160×120).
    frame_stack :
        Number of most-recent frames in the ``spatial`` observation channel axis.
    action_mode :
        ``"combinations"`` or ``"single"`` — see :mod:`games.vizdoom.actions`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: str = DEFAULT_SCENARIO,
        reward_config: VizDoomRewardConfig | None = None,
        max_episode_steps: int = 100,
        frame_skip: int = 4,
        frame_width: int = 64,
        frame_height: int = 48,
        frame_stack: int = 4,
        action_mode: str = "combinations",
    ) -> None:
        super().__init__()
        if frame_skip < 1 or frame_stack < 1:
            raise ValueError("frame_skip and frame_stack must be >= 1")
        if not (1 <= frame_width <= SOURCE_WIDTH and 1 <= frame_height <= SOURCE_HEIGHT):
            raise ValueError(
                f"frame size must be within {SOURCE_WIDTH}x{SOURCE_HEIGHT}, got {frame_width}x{frame_height}"
            )

        self._scenario = scenario
        self._reward_config = reward_config or VizDoomRewardConfig()
        self._reward_calc = VizDoomRewardCalculator(self._reward_config)
        self._max_episode_steps = max(1, int(max_episode_steps))
        self._frame_skip = int(frame_skip)
        self._frame_w = int(frame_width)
        self._frame_h = int(frame_height)
        self._frame_stack = int(frame_stack)

        vzd = _import_vizdoom()
        game = load_game(scenario)
        game.set_window_visible(False)
        game.set_screen_format(vzd.ScreenFormat.GRAY8)
        game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        game.set_console_enabled(False)
        # Keep the engine's _vizdoom.ini out of the working directory (it would
        # otherwise be written into whatever cwd the run was launched from).
        self._ini_dir = tempfile.mkdtemp(prefix="vizdoom_")
        game.set_doom_config_path(os.path.join(self._ini_dir, "_vizdoom.ini"))
        game.init()
        self._game = game

        buttons = game.get_available_buttons()
        self._button_names = [button_name(b, i) for i, b in enumerate(buttons)]
        self._variables = list(game.get_available_game_variables())
        self._var_names = [str(getattr(v, "name", v)).lower() for v in self._variables]
        self._button_table = build_button_table(len(buttons), action_mode)
        self._n_actions = int(self._button_table.shape[0])
        self.obs_spec = build_obs_spec(self._var_names)

        # Nearest-neighbour sampling indices (precomputed once).
        self._rows = np.minimum((np.arange(self._frame_h) * SOURCE_HEIGHT) // self._frame_h, SOURCE_HEIGHT - 1)
        self._cols = np.minimum((np.arange(self._frame_w) * SOURCE_WIDTH) // self._frame_w, SOURCE_WIDTH - 1)

        self.observation_space = spaces.Dict(
            {
                "flat": spaces.Box(-np.inf, np.inf, shape=(self.obs_spec.dim,), dtype=np.float32),
                "spatial": spaces.Box(
                    0.0, 1.0, shape=(self._frame_stack, self._frame_h, self._frame_w), dtype=np.float32
                ),
            }
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([float(self._n_actions - 1)], dtype=np.float32),
            dtype=np.float32,
        )

        # Per-episode state — all reset in reset(); bounded (deque maxlen / ≤ n_actions keys).
        self._frames: deque[np.ndarray] = deque(maxlen=self._frame_stack)
        self._step_count: int = 0
        self._episode_action_counts: dict[int, int] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_actions(self) -> int:
        return self._n_actions

    @property
    def n_channels(self) -> int:
        return self._frame_stack

    @property
    def button_names(self) -> list[str]:
        return list(self._button_names)

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._game.set_seed(int(seed) & 0x7FFFFFFF)
        self._game.new_episode()
        self._step_count = 0
        self._episode_action_counts = {}
        self._frames.clear()
        self._reward_calc.reset()
        first = self._grab_frame()
        for _ in range(self._frame_stack):
            self._frames.append(first)
        return self._build_obs(None), {}

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        idx = self._action_to_index(action)
        native = float(self._game.make_action(self._button_table[idx].tolist(), self._frame_skip))
        self._step_count += 1
        self._episode_action_counts[idx] = self._episode_action_counts.get(idx, 0) + 1

        finished = bool(self._game.is_episode_finished())
        dead = bool(self._game.is_player_dead())
        timeout = int(self._game.get_episode_timeout())
        scenario_timeout = finished and not dead and timeout > 0 and self._game.get_episode_time() >= timeout
        step_cap = (not finished) and self._step_count >= self._max_episode_steps
        timed_out = scenario_timeout or step_cap
        terminated = finished and not scenario_timeout
        truncated = timed_out

        self._frames.append(self._grab_frame())

        info = self._get_game_info()
        info.update(
            native_reward=native,
            action_index=idx,
            player_dead=dead,
            timed_out=timed_out,
            termination_reason=("death" if dead else "finish") if terminated else ("timeout" if truncated else None),
        )
        if terminated or truncated:
            info["episode_action_counts"] = dict(self._episode_action_counts)
            info["episode_action_name_map"] = {i: self._action_name(i) for i in range(self._n_actions)}

        reward = self._reward_calc.compute(
            prev_state=None,
            curr_state=None,
            finished=terminated or scenario_timeout,
            elapsed_s=self._step_count * self._frame_skip / DOOM_TICS_PER_SECOND,
            info=info,
        )
        return self._build_obs(None), reward, terminated, truncated, info

    def close(self) -> None:
        try:
            self._game.close()
        except Exception:  # pragma: no cover — best effort
            logger.debug("DoomGame.close() raised", exc_info=True)
        shutil.rmtree(getattr(self, "_ini_dir", ""), ignore_errors=True)

    # ------------------------------------------------------------------
    # BaseGameEnv hooks
    # ------------------------------------------------------------------

    def _get_game_info(self) -> dict:
        return {
            "game_variables": {
                n: float(self._game.get_game_variable(v)) for n, v in zip(self._var_names, self._variables)
            }
        }

    def _build_obs(self, step: Any) -> dict:
        flat = np.empty(self.obs_spec.dim, dtype=np.float32)
        flat[0] = min(1.0, self._step_count / self._max_episode_steps)
        for i, var in enumerate(self._variables):
            flat[1 + i] = self._game.get_game_variable(var)
        spatial = np.stack(list(self._frames)).astype(np.float32) / 255.0
        return {"flat": flat, "spatial": spatial}

    def get_episode_time_limit(self) -> float:
        return self._max_episode_steps * self._frame_skip / DOOM_TICS_PER_SECOND

    def set_episode_time_limit(self, seconds: float) -> None:
        self._max_episode_steps = max(1, int(seconds * DOOM_TICS_PER_SECOND / self._frame_skip))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _grab_frame(self) -> np.ndarray:
        """Return the current downsampled grayscale frame (uint8, H×W); zeros when no state (episode over)."""
        state = self._game.get_state()
        if state is None or state.screen_buffer is None:
            return np.zeros((self._frame_h, self._frame_w), dtype=np.uint8)
        buf = np.asarray(state.screen_buffer, dtype=np.uint8)
        return np.ascontiguousarray(buf[np.ix_(self._rows, self._cols)])

    def _action_to_index(self, action: Any) -> int:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0
        idx = int(round(float(arr[0])))
        return idx if 0 <= idx < self._n_actions else 0

    def _action_name(self, idx: int) -> str:
        pressed = [n for n, on in zip(self._button_names, self._button_table[idx]) if on]
        return "+".join(pressed) if pressed else "noop"


def make_env(
    experiment_dir: str | Path,
    scenario: str = DEFAULT_SCENARIO,
    max_episode_time_s: float = 10.0,
    frame_skip: int = 4,
    frame_width: int = 64,
    frame_height: int = 48,
    frame_stack: int = 4,
    action_mode: str = "combinations",
) -> VizDoomEnv:
    """Factory that wires up a VizDoomEnv from an experiment directory."""
    reward_cfg_path = Path(experiment_dir) / "reward_config.yaml"
    reward_config = (
        VizDoomRewardConfig.from_yaml(str(reward_cfg_path)) if reward_cfg_path.exists() else VizDoomRewardConfig()
    )
    return VizDoomEnv(
        scenario=scenario,
        reward_config=reward_config,
        max_episode_steps=max(1, int(max_episode_time_s * DOOM_TICS_PER_SECOND / frame_skip)),
        frame_skip=frame_skip,
        frame_width=frame_width,
        frame_height=frame_height,
        frame_stack=frame_stack,
        action_mode=action_mode,
    )
